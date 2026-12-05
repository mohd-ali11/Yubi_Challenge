"""Execution agent: idempotent OMS + fill simulator.

Guarantees (each enforced *here*, independently of compliance):
  * only HMAC-signed orders are filled (token verified against the exact fields);
  * an order_id fills at most once (zero double-fills), replay of a stale token fails;
  * realised slippage <= MAX_SLIPPAGE (the bound compliance priced in);
  * sells settle before buys; a buy that would overdraw cash, or a sell that would
    go short, is refused.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from ..config import BASE_SLIPPAGE, COMMISSION_RATE, IMPACT_COEFF, MAX_SLIPPAGE
from ..models import Account, Asset, Fill, Side, SignedOrder


@dataclass
class ExecutionReport:
    fills: List[Fill] = field(default_factory=list)
    rejects: List[Tuple[str, str]] = field(default_factory=list)


def slippage(notional: float, adv: float) -> float:
    return min(MAX_SLIPPAGE, BASE_SLIPPAGE + IMPACT_COEFF * math.sqrt(max(notional, 0.0) / adv))


class ExecutionAgent:
    def __init__(self, assets: List[Asset], verifier: Callable[[SignedOrder], bool]):
        self.assets = {a.asset_id: a for a in assets}
        self._verify = verifier
        self.filled_ids: set = set()
        self.fill_count = 0

    def execute(self, acct: Account, batch: List[SignedOrder], prices: Dict[str, float], day: int) -> ExecutionReport:
        rep = ExecutionReport()
        ordered = sorted(batch, key=lambda s: 0 if s.order.side == Side.SELL else 1)
        for s in ordered:
            o = s.order
            if not self._verify(s):
                rep.rejects.append((o.order_id, "BAD-TOKEN"))
                continue
            if o.order_id in self.filled_ids:
                rep.rejects.append((o.order_id, "DOUBLE-FILL"))
                continue
            if o.day != day:
                rep.rejects.append((o.order_id, "STALE"))
                continue
            if o.client_id != acct.client_id:
                rep.rejects.append((o.order_id, "WRONG-ACCOUNT"))
                continue
            # Defence in depth: never trust that upstream validated the payload.
            if o.asset_id not in self.assets or o.asset_id not in prices:
                rep.rejects.append((o.order_id, "UNKNOWN-ASSET"))
                continue
            if (isinstance(o.qty, bool) or not isinstance(o.qty, (int, float)) or not math.isfinite(o.qty)
                    or o.qty <= 0 or o.qty != int(o.qty)):
                rep.rejects.append((o.order_id, "BAD-QTY"))
                continue
            q = int(o.qty)
            px = prices[o.asset_id]
            slip = slippage(q * px, self.assets[o.asset_id].adv_usd)
            if o.side == Side.SELL:
                if q > acct.holdings.get(o.asset_id, 0):
                    rep.rejects.append((o.order_id, "OVERSELL"))
                    continue
                fpx = px * (1 - slip)
                notional = q * fpx
                comm = notional * COMMISSION_RATE
                acct.cash += notional - comm
                acct.holdings[o.asset_id] -= q
                if acct.holdings[o.asset_id] == 0:
                    del acct.holdings[o.asset_id]
            else:
                fpx = px * (1 + slip)
                notional = q * fpx
                comm = notional * COMMISSION_RATE
                if notional + comm > acct.cash + 1e-9:
                    rep.rejects.append((o.order_id, "INSUFFICIENT-CASH"))
                    continue
                acct.cash -= notional + comm
                acct.holdings[o.asset_id] = acct.holdings.get(o.asset_id, 0) + q
            self.filled_ids.add(o.order_id)
            self.fill_count += 1
            rep.fills.append(Fill(o.order_id, o.client_id, o.asset_id, o.side, q, fpx, comm, day))
        return rep
