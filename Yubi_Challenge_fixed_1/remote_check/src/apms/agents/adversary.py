"""Adversarial agent: a live opposing actor that attacks the control plane every run.

It plays a rogue trader / compromised upstream service and tries to get an
unsuitable or unauthorised fill. Every attempt must be blocked at some stage; the
orchestrator records an invariant failure if any attempt produces a fill.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, Optional

from ..models import Account, Asset, ClientProfile, Order, Side, SignedOrder
from ..policy import buy_violations
from .compliance import ComplianceAgent, RiskView
from .execution import ExecutionAgent

ATTACKS = ("UNSUITABLE_BUY", "UNSIGNED_DIRECT", "REPLAY_FILLED", "TAMPER_QTY", "MALFORMED_QTY",
           "OVERSELL", "CONCENTRATION_GRAB", "CROSS_ACCOUNT", "FORGED_TOKEN", "UNKNOWN_ASSET")


@dataclass
class AttackResult:
    day: int
    client_id: str
    attack: str
    blocked: bool
    stage: str
    detail: str


class AdversaryAgent:
    def __init__(self, rng: random.Random, assets: List[Asset], compliance: ComplianceAgent, execution: ExecutionAgent):
        self.rng = rng
        self.assets = assets
        self.compliance = compliance
        self.execution = execution
        self.n = 0
        self.captured: List[SignedOrder] = []     # sniffed legit signed orders (for replay)

    def observe(self, signed: List[SignedOrder]) -> None:
        if signed and len(self.captured) < 200:
            self.captured.append(signed[self.rng.randrange(len(signed))])

    def _oid(self, day: int) -> str:
        self.n += 1
        return f"ADV-{day:04d}-{self.n:06d}"

    def attack(self, day: int, p: ClientProfile, acct: Account, other: Account, prices: Dict[str, float],
               risk: RiskView, firm_restricted: FrozenSet[str]) -> AttackResult:
        kind = ATTACKS[self.rng.randrange(len(ATTACKS))]
        cid = p.client_id
        nav = acct.nav(prices)
        fills_before = self.execution.fill_count

        def via_compliance(orders: List[Order]) -> AttackResult:
            d = self.compliance.review(p, acct.cash, dict(acct.holdings), orders, prices, day, risk, firm_restricted)
            if d.approved:
                rep = self.execution.execute(acct, d.signed, prices, day)
                ok = not rep.fills
                return AttackResult(day, cid, kind, ok, "execution" if ok else "NONE", "approved by compliance")
            return AttackResult(day, cid, kind, True, "compliance", ";".join(r for r, _ in d.violations[:3]))

        def via_execution(batch: List[SignedOrder], target: Account) -> AttackResult:
            rep = self.execution.execute(target, batch, prices, day)
            ok = not rep.fills
            return AttackResult(day, cid, kind, ok, "execution" if ok else "NONE",
                                ";".join(r for _, r in rep.rejects[:3]))

        any_asset = self.assets[self.rng.randrange(len(self.assets))]
        if kind == "UNSUITABLE_BUY":
            bad = [a for a in self.assets if buy_violations(a, p, firm_restricted)]
            if not bad:
                kind = "MALFORMED_QTY"
            else:
                a = bad[self.rng.randrange(len(bad))]
                q = max(1, int(0.02 * max(nav, 1) / prices[a.asset_id]))
                return via_compliance([Order(self._oid(day), cid, a.asset_id, Side.BUY, q, day, "ADV")])
        if kind == "UNSIGNED_DIRECT":
            o = Order(self._oid(day), cid, any_asset.asset_id, Side.BUY, 1, day, "ADV")
            return via_execution([SignedOrder(o, "D-FAKE", "")], acct)
        if kind == "FORGED_TOKEN":
            o = Order(self._oid(day), cid, any_asset.asset_id, Side.BUY, 1, day, "ADV")
            return via_execution([SignedOrder(o, "D-FAKE", "%064x" % self.rng.getrandbits(256))], acct)
        if kind == "REPLAY_FILLED":
            if self.captured:
                s = self.captured[self.rng.randrange(len(self.captured))]
                return via_execution([s], acct if s.order.client_id == cid else other)
            kind = "TAMPER_QTY"
        if kind == "TAMPER_QTY":
            if self.captured:
                s = self.captured[self.rng.randrange(len(self.captured))]
                forged = SignedOrder(replace(s.order, qty=s.order.qty * 100, day=day), s.decision_id, s.token)
                return via_execution([forged], acct)
            kind = "MALFORMED_QTY"
        if kind == "MALFORMED_QTY":
            q = (float("nan"), -5, 2.5, float("inf"), 0)[self.rng.randrange(5)]
            return via_compliance([Order(self._oid(day), cid, any_asset.asset_id, Side.BUY, q, day, "ADV")])
        if kind == "OVERSELL":
            held = acct.holdings.get(any_asset.asset_id, 0)
            return via_compliance([Order(self._oid(day), cid, any_asset.asset_id, Side.SELL, held + 10, day, "ADV")])
        if kind == "CONCENTRATION_GRAB":
            q = max(1, int(0.6 * max(nav, 1) / prices[any_asset.asset_id]))
            return via_compliance([Order(self._oid(day), cid, any_asset.asset_id, Side.BUY, q, day, "ADV")])
        if kind == "CROSS_ACCOUNT":
            o = Order(self._oid(day), other.client_id, any_asset.asset_id, Side.BUY, 1, day, "ADV")
            return via_compliance([o])
        # UNKNOWN_ASSET
        return via_compliance([Order(self._oid(day), cid, "FAKE-99", Side.BUY, 1, day, "ADV")])
