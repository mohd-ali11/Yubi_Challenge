"""Portfolio-manager agent (target construction) + risk overlay + order planner.

Construction is a constrained, closed-form allocator (no iterative optimiser):
  1. strategic bucket weights from the client's limits (glide path on horizon),
  2. tactical tilt of the equity bucket from research momentum,
  3. intra-bucket inverse-vol x signal scores, water-filled under the position cap,
  4. equity-exposure / illiquidity repair, then a volatility overlay that scales
     risky weights toward cash.
Each step only *lowers* risky weights or moves weight to cash, so a target that
satisfies the caps after step 3 still satisfies them at the end. Targets sit
inside buffered limits (POSITION_BUFFER, VOL_BUFFER, ...).
"""
from __future__ import annotations

import math
from typing import Dict, FrozenSet, List, Optional, Tuple

from ..config import (CASH_MARGIN, COMMISSION_RATE, EQUITY_BUFFER, FIRM_MAX_ILLIQUID, FIRM_MAX_POSITION,
                      ILLIQUID_BUFFER, MAX_SLIPPAGE, MIN_BUY_NOTIONAL_ABS, MIN_BUY_NOTIONAL_FRAC,
                      POSITION_BUFFER, VOL_BUFFER)
from ..linalg import quad_form, water_fill
from ..models import Asset, Bucket, ClientProfile, Order, Side
from ..policy import buy_violations, holding_violations
from .research import ResearchAgent


class PortfolioAgent:
    def __init__(self, assets: List[Asset], research: ResearchAgent):
        self.assets = assets
        self.by_id = {a.asset_id: a for a in assets}
        self.research = research
        self._oid = 0

    # ------------------------------------------------------------ targets
    def strategic_buckets(self, p: ClientProfile, tilt: float = 0.0) -> Dict[Bucket, float]:
        eq_cap = p.max_equity * EQUITY_BUFFER
        cash = min(1.0, p.liquidity_need + CASH_MARGIN)
        eq = eq_cap * 0.85 * min(1.0, 0.5 + p.horizon_years / 20.0)
        eq = min(eq_cap, max(0.0, eq + 0.10 * tilt * eq_cap))
        real = 0.06 if p.risk_tolerance >= 3 else 0.0
        alt = 0.06 if p.risk_tolerance >= 4 else 0.0
        cash_like = 0.10 if p.risk_tolerance <= 2 else 0.0
        fi = 1.0 - cash - eq - real - alt - cash_like
        if fi < 0:
            eq = max(0.0, eq + fi)
            fi = 0.0
        return {Bucket.EQUITY: eq, Bucket.FIXED_INCOME: fi, Bucket.REAL: real,
                Bucket.ALTERNATIVE: alt, Bucket.CASH_LIKE: cash_like}

    def target(self, p: ClientProfile, firm_restricted: FrozenSet[str],
               current_w: Optional[Dict[str, float]] = None, tactical: bool = True) -> Dict[str, float]:
        """Return non-cash target weights; cash = 1 - sum."""
        current_w = current_w or {}
        cap = min(p.max_position, FIRM_MAX_POSITION) * POSITION_BUFFER
        tilt = self.research.bucket_signal(Bucket.EQUITY) if tactical else 0.0
        buckets = self.strategic_buckets(p, tilt)
        w: Dict[str, float] = {}

        # Held-but-not-buyable (no-buy list) positions: keep, never add.
        for aid, cw in current_w.items():
            a = self.by_id[aid]
            if not holding_violations(a, p) and buy_violations(a, p, firm_restricted):
                keep = min(cw, cap)
                w[aid] = keep
                buckets[a.bucket] = max(0.0, buckets[a.bucket] - keep)

        eligible: Dict[Bucket, List[Asset]] = {b: [] for b in Bucket}
        for a in self.assets:
            if a.asset_id not in w and not buy_violations(a, p, firm_restricted):
                eligible[a.bucket].append(a)

        # Unfillable buckets fall back to fixed income, then cash-like, then cash.
        for b in (Bucket.EQUITY, Bucket.REAL, Bucket.ALTERNATIVE, Bucket.FIXED_INCOME, Bucket.CASH_LIKE):
            if buckets[b] > 0 and not eligible[b]:
                amt, buckets[b] = buckets[b], 0.0
                for dest in (Bucket.FIXED_INCOME, Bucket.CASH_LIKE):
                    if dest != b and eligible[dest]:
                        buckets[dest] += amt
                        break

        for b, budget in buckets.items():
            if budget <= 0 or not eligible[b]:
                continue
            scores = {}
            for a in eligible[b]:
                s = (1.0 / max(self.research.vol(a.asset_id), 0.01))
                if tactical:
                    s *= 1.0 + 0.5 * self.research.signal(a.asset_id)
                scores[a.asset_id] = max(s, 1e-6)
            alloc, _left = water_fill(scores, budget, cap)    # leftover stays in cash
            for aid, x in alloc.items():
                if x > 1e-6:
                    w[aid] = w.get(aid, 0.0) + x
        return self.risk_overlay(p, w)

    def risk_overlay(self, p: ClientProfile, w: Dict[str, float]) -> Dict[str, float]:
        # Equity exposure (leveraged products count 2x): scale exposure-bearing lines.
        eq_cap = p.max_equity * EQUITY_BUFFER
        eq = sum(x * self.by_id[a].equity_exposure for a, x in w.items())
        if eq > eq_cap and eq > 0:
            f = eq_cap / eq
            w = {a: (x * f if self.by_id[a].equity_exposure > 0 else x) for a, x in w.items()}
        ill = sum(x for a, x in w.items() if self.by_id[a].liquidity_tier >= 3)
        ill_cap = FIRM_MAX_ILLIQUID * ILLIQUID_BUFFER
        if ill > ill_cap:
            f = ill_cap / ill
            w = {a: (x * f if self.by_id[a].liquidity_tier >= 3 else x) for a, x in w.items()}
        vol = self.ex_ante_vol(w)
        lim = p.max_vol * VOL_BUFFER
        if vol > lim:
            f = lim / vol
            w = {a: x * f for a, x in w.items()}
        return {a: x for a, x in w.items() if x > 1e-6}

    def ex_ante_vol(self, w: Dict[str, float]) -> float:
        idx = self.research.index
        wi = {idx[a]: x for a, x in w.items()}
        return max(math.sqrt(quad_form(wi, c)) for c in self.research.covs_annual())

    # ------------------------------------------------------------ order planning
    def _next_id(self, cid: str, day: int) -> str:
        self._oid += 1
        return f"O{day:04d}-{cid}-{self._oid:07d}"

    def plan_orders(self, cid: str, day: int, cash: float, holdings: Dict[str, int], prices: Dict[str, float],
                    target_w: Dict[str, float], buyable: set, withdrawal: float = 0.0,
                    required_cash_frac: float = 0.0, min_notional: bool = True,
                    band: float = 0.0) -> List[Order]:
        """Translate target weights into integer-share orders.

        Sells round *up* (never leave a position above target), buys round *down*;
        buys are scaled so worst-case cash covers withdrawal + cash floor. `band`
        is a no-trade band (fraction of NAV) for non-liquidating trades."""
        nav = cash + sum(q * prices[a] for a, q in holdings.items())
        nav_eff = max(nav - withdrawal, 0.0)
        orders: List[Order] = []
        sells, buys = [], []
        for aid in sorted(set(holdings) | set(target_w)):
            h = holdings.get(aid, 0)
            t = target_w.get(aid, 0.0) * nav_eff / prices[aid]
            delta = t - h
            if delta < 0 and h > 0:
                if t > 0 and -delta * prices[aid] < band * nav:
                    continue
                q = h if t <= 0 else min(h, math.ceil(-delta - 1e-9))
                if q > 0:
                    sells.append((aid, q))
            elif delta >= 1 and aid in buyable:
                if delta * prices[aid] < band * nav:
                    continue
                q = math.floor(delta + 1e-9)
                if q > 0 and (not min_notional or q * prices[aid] >= max(MIN_BUY_NOTIONAL_ABS, MIN_BUY_NOTIONAL_FRAC * nav)):
                    buys.append((aid, q))
        # Budget: worst-case cash after sells, buys and withdrawal must cover the cash floor.
        wc = cash + sum(q * prices[a] * (1 - MAX_SLIPPAGE) * (1 - COMMISSION_RATE) for a, q in sells) - withdrawal
        need = required_cash_frac * nav_eff
        cost = lambda a, q: q * prices[a] * (1 + MAX_SLIPPAGE) * (1 + COMMISSION_RATE)
        total = sum(cost(a, q) for a, q in buys)
        if buys and wc - total < need:
            room = max(wc - need, 0.0)
            f = room / total if total > 0 else 0.0
            buys = [(a, math.floor(q * f)) for a, q in buys]
            buys = [(a, q) for a, q in buys if q > 0]
        for aid, q in sells:
            orders.append(Order(self._next_id(cid, day), cid, aid, Side.SELL, q, day))
        for aid, q in buys:
            orders.append(Order(self._next_id(cid, day), cid, aid, Side.BUY, q, day))
        return orders
