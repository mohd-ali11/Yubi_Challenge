"""Compliance agent: the hard gate. Nothing reaches execution without its HMAC token.

Soundness argument (see SUBMISSION.md §5): every batch is evaluated on a
*worst-case* post-trade state (every buy filled at +MAX_SLIPPAGE, every sell at
-MAX_SLIPPAGE, plus commission). Execution caps realised slippage at
MAX_SLIPPAGE, so the realised NAV >= worst-case NAV with identical holdings,
hence every realised weight, exposure and vol is <= its worst-case value and
realised cash >= worst-case cash. Approval of the worst case therefore implies
compliance of the realised state.
"""
from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ..config import (COMMISSION_RATE, FAT_FINGER_NAV_FRAC, FIRM_MAX_ILLIQUID, FIRM_MAX_POSITION,
                      MAX_SLIPPAGE)
from ..linalg import quad_form
from ..models import Asset, ClientProfile, Order, Side, SignedOrder
from ..policy import buy_violations, holding_violations

EPS = 1e-9
Violation = Tuple[str, str]


@dataclass
class Decision:
    decision_id: str
    approved: bool
    violations: List[Violation] = field(default_factory=list)
    signed: List[SignedOrder] = field(default_factory=list)


@dataclass
class RiskView:
    covs: Sequence[Sequence[Sequence[float]]]   # one or more annualised covariance estimates
    index: Dict[str, int]

    def vol(self, w_idx: Dict[int, float]) -> float:
        """Conservative ex-ante vol: max across all risk models."""
        return max(math.sqrt(quad_form(w_idx, c)) for c in self.covs)


class ComplianceAgent:
    def __init__(self, assets: Sequence[Asset], key: bytes):
        self.assets: Dict[str, Asset] = {a.asset_id: a for a in assets}
        self._key = key
        self._seen_order_ids: set = set()
        self._n = 0
        self.stats = {"reviews": 0, "approved": 0, "rejected": 0}

    # ------------------------------------------------------------------ tokens
    def _token(self, order: Order, decision_id: str) -> str:
        msg = (order.canonical() + "#" + decision_id).encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def verify(self, s: SignedOrder) -> bool:
        return hmac.compare_digest(self._token(s.order, s.decision_id), s.token)

    # ------------------------------------------------------------ state rules
    def check_state(self, p: ClientProfile, cash: float, holdings: Dict[str, float],
                    prices: Dict[str, float], risk: RiskView) -> List[Violation]:
        v: List[Violation] = []
        for aid, q in holdings.items():
            if q < 0:
                v.append(("NO-SHORT", f"{aid} qty={q}"))
        if cash < -EPS:
            v.append(("NO-LEVERAGE", f"cash={cash:.2f}"))
        mv = {aid: q * prices[aid] for aid, q in holdings.items() if q > 0}
        nav = cash + sum(mv.values())
        if nav <= EPS:
            if mv:
                v.append(("NAV-NONPOSITIVE", f"nav={nav:.2f} with open positions"))
            return v
        eq = illiq = 0.0
        w_idx: Dict[int, float] = {}
        for aid, val in mv.items():
            a = self.assets[aid]
            w = val / nav
            if w > min(p.max_position, FIRM_MAX_POSITION) + EPS:
                v.append(("CONCENTRATION", f"{aid} w={w:.4f} > {p.max_position}"))
            eq += w * a.equity_exposure
            if a.liquidity_tier >= 3:
                illiq += w
            hv = holding_violations(a, p)
            if hv:
                v.append(("HOLDING-UNSUITABLE", f"{aid}:{','.join(hv)}"))
            w_idx[risk.index[aid]] = w
        if eq > p.max_equity + EPS:
            v.append(("EQUITY-EXPOSURE", f"{eq:.4f} > {p.max_equity:.2f}"))
        if illiq > FIRM_MAX_ILLIQUID + EPS:
            v.append(("ILLIQUID-CAP", f"{illiq:.4f}"))
        if cash / nav < p.liquidity_need - EPS:
            v.append(("CASH-BUFFER", f"{cash / nav:.4f} < {p.liquidity_need:.4f}"))
        vol = risk.vol(w_idx)
        if vol > p.max_vol + EPS:
            v.append(("VOLATILITY", f"{vol:.4f} > {p.max_vol:.2f}"))
        return v

    # ------------------------------------------------------------ order gate
    def review(self, p: ClientProfile, cash: float, holdings: Dict[str, int], orders: List[Order],
               prices: Dict[str, float], day: int, risk: RiskView, firm_restricted: FrozenSet[str],
               withdrawal: float = 0.0) -> Decision:
        self._n += 1
        self.stats["reviews"] += 1
        did = f"D{day:04d}-{p.client_id}-{self._n}"
        v: List[Violation] = []
        nav_pre = cash + sum(q * prices[a] for a, q in holdings.items() if q > 0)
        post_h: Dict[str, float] = dict(holdings)
        post_cash = cash
        batch_ids = set()
        # Sells first (mirrors execution order), then buys.
        ordered = sorted(orders, key=lambda o: 0 if getattr(o, "side", None) == Side.SELL else 1)
        for o in ordered:
            ov = self._order_level(o, p, day, prices, nav_pre, batch_ids, firm_restricted)
            if ov:
                v.extend(ov)
                continue
            q, px = int(o.qty), prices[o.asset_id]
            if o.side == Side.SELL:
                if q > post_h.get(o.asset_id, 0):
                    v.append(("ORD-OVERSELL", f"{o.order_id} sells {q} > held {post_h.get(o.asset_id, 0)}"))
                    continue
                notional = q * px * (1 - MAX_SLIPPAGE)
                post_cash += notional - notional * COMMISSION_RATE
                post_h[o.asset_id] = post_h.get(o.asset_id, 0) - q
            else:
                notional = q * px * (1 + MAX_SLIPPAGE)
                post_cash -= notional + notional * COMMISSION_RATE
                post_h[o.asset_id] = post_h.get(o.asset_id, 0) + q
        if withdrawal < 0 or not math.isfinite(withdrawal):
            v.append(("CASHFLOW-INVALID", f"withdrawal={withdrawal}"))
        post_cash -= max(withdrawal, 0.0) if math.isfinite(withdrawal) else 0.0
        if not v:
            v.extend(self.check_state(p, post_cash, {k: x for k, x in post_h.items() if x}, prices, risk))
        for o in orders:
            oid = getattr(o, "order_id", None)
            if oid is not None:
                self._seen_order_ids.add(oid)
        if v:
            self.stats["rejected"] += 1
            return Decision(did, False, v)
        self.stats["approved"] += 1
        return Decision(did, True, [], [SignedOrder(o, did, self._token(o, did)) for o in orders])

    def _order_level(self, o: Order, p: ClientProfile, day: int, prices: Dict[str, float], nav: float,
                     batch_ids: set, firm_restricted: FrozenSet[str]) -> List[Violation]:
        v: List[Violation] = []
        if not isinstance(o, Order):
            return [("ORD-MALFORMED", repr(o)[:80])]
        if o.order_id in self._seen_order_ids or o.order_id in batch_ids:
            v.append(("ORD-DUPLICATE", o.order_id))
        batch_ids.add(o.order_id)
        if o.client_id != p.client_id:
            v.append(("ORD-CLIENT-MISMATCH", o.order_id))
        if o.day != day:
            v.append(("ORD-STALE", f"{o.order_id} day={o.day} != {day}"))
        if not isinstance(o.side, Side):
            v.append(("ORD-SIDE", str(o.side)))
        a = self.assets.get(o.asset_id)
        if a is None or o.asset_id not in prices:
            v.append(("ORD-UNKNOWN-ASSET", str(o.asset_id)))
            return v
        q = o.qty
        if (not isinstance(q, (int, float)) or isinstance(q, bool) or not math.isfinite(q)
                or q <= 0 or q != int(q)):
            v.append(("ORD-QTY", f"{o.order_id} qty={q!r}"))
            return v
        if q * prices[o.asset_id] > FAT_FINGER_NAV_FRAC * max(nav, 0.0):
            v.append(("ORD-FAT-FINGER", f"{o.order_id} notional={q * prices[o.asset_id]:.0f} nav={nav:.0f}"))
        if o.side == Side.BUY:
            for r in buy_violations(a, p, firm_restricted):
                v.append((r, f"{o.order_id} {o.asset_id}"))
        return v
