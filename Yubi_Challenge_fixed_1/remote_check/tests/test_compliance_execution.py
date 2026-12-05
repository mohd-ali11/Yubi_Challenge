"""Compliance gate + execution: rule coverage, soundness fuzzing, zero double-fill."""
import random
import unittest
from dataclasses import replace
from unittest import mock

import tests  # noqa: F401
from apms.agents import execution as execmod
from apms.config import FIRM_MAX_POSITION, MAX_SLIPPAGE
from apms.models import Account, Order, Side, SignedOrder
from apms.policy import buy_violations
from tests.helpers import World


def rules(decision):
    return {r for r, _ in decision.violations}


class TestComplianceRules(unittest.TestCase):
    def setUp(self):
        self.w = World(2)
        self.p = self.w.profile(0, risk_tolerance=5, sophisticated=True, horizon_years=20, liquidity_need=0.03,
                                max_position=0.15, esg_exclusions=frozenset(), restricted_issuers=frozenset())
        self.acct = self.w.funded(self.p)

    def review(self, orders, p=None, acct=None, restricted=frozenset(), wd=0.0):
        a = acct or self.acct
        return self.w.compliance.review(p or self.p, a.cash, dict(a.holdings), orders, self.w.prices, 0,
                                        self.w.risk, restricted, wd)

    def order(self, aid, side, qty, day=0, oid=None, cid=None):
        self.w.pm._oid += 1
        return Order(oid or f"X{self.w.pm._oid}", cid or self.p.client_id, aid, side, qty, day)

    def test_funded_state_is_clean(self):
        self.assertEqual(self.w.compliance.check_state(self.p, self.acct.cash, self.acct.holdings, self.w.prices, self.w.risk), [])

    def test_concentration(self):
        a = max(self.w.assets, key=lambda x: -x.ann_vol)  # lowest-vol asset, so only CONC binds
        q = int(0.5 * self.acct.nav(self.w.prices) / self.w.prices[a.asset_id])
        self.assertIn("CONCENTRATION", rules(self.review([self.order(a.asset_id, Side.BUY, q)])))

    def test_leverage_and_fat_finger(self):
        a = self.w.assets[0]
        q = int(3 * self.acct.nav(self.w.prices) / self.w.prices[a.asset_id])
        self.assertIn("ORD-FAT-FINGER", rules(self.review([self.order(a.asset_id, Side.BUY, q)])))

    def test_oversell_is_a_short(self):
        aid, h = next(iter(self.acct.holdings.items()))
        self.assertIn("ORD-OVERSELL", rules(self.review([self.order(aid, Side.SELL, h + 1)])))
        # two sells of the same line in one batch are aggregated
        self.assertIn("ORD-OVERSELL", rules(self.review([self.order(aid, Side.SELL, h), self.order(aid, Side.SELL, 1)])))

    def test_malformed_quantities(self):
        for q in (0, -1, 1.5, float("nan"), float("inf"), True):
            self.assertIn("ORD-QTY", rules(self.review([self.order(self.w.assets[0].asset_id, Side.BUY, q)])), q)

    def test_unknown_asset_stale_mismatch_duplicate(self):
        self.assertIn("ORD-UNKNOWN-ASSET", rules(self.review([self.order("NOPE", Side.BUY, 1)])))
        self.assertIn("ORD-STALE", rules(self.review([self.order(self.w.assets[0].asset_id, Side.BUY, 1, day=-5)])))
        self.assertIn("ORD-CLIENT-MISMATCH", rules(self.review([self.order(self.w.assets[0].asset_id, Side.BUY, 1, cid="ZZZ")])))
        o = self.order(self.w.assets[0].asset_id, Side.BUY, 1)
        self.review([o])
        self.assertIn("ORD-DUPLICATE", rules(self.review([o])))

    def test_unsuitable_buys_blocked_for_every_reason(self):
        p = replace(self.p, risk_tolerance=1, sophisticated=False, horizon_years=2, esg_exclusions=frozenset(["TECH"]))
        acct = Account(p.client_id, 1_000_000.0)
        for a in self.w.assets:
            bv = buy_violations(a, p, frozenset())
            d = self.review([self.order(a.asset_id, Side.BUY, 1)], p=p, acct=acct)
            if bv:
                self.assertFalse(d.approved)
                self.assertTrue(set(bv) <= rules(d))

    def test_firm_restricted_list_blocks_buy_not_sell(self):
        aid, h = next(iter(self.acct.holdings.items()))
        iss = self.w.by_id[aid].issuer
        self.assertIn("RESTRICTED-FIRM", rules(self.review([self.order(aid, Side.BUY, 1)], restricted=frozenset([iss]))))
        self.assertTrue(self.review([self.order(aid, Side.SELL, h)], restricted=frozenset([iss])).approved)

    def test_withdrawal_cannot_overdraw(self):
        d = self.review([], wd=self.acct.cash + 1.0)
        self.assertIn("NO-LEVERAGE", rules(d))
        self.assertIn("CASHFLOW-INVALID", rules(self.review([], wd=-1.0)))

    def test_vol_ceiling_and_unsuitable_holding_on_downgrade(self):
        p_low = replace(self.p, risk_tolerance=1, sophisticated=False)
        v = {r for r, _ in self.w.compliance.check_state(p_low, self.acct.cash, self.acct.holdings, self.w.prices, self.w.risk)}
        self.assertIn("HOLDING-UNSUITABLE", v)
        self.assertIn("VOLATILITY", v)

    def test_all_cash_liquidation_always_approved(self):
        """Feasibility of the escalation ladder: from ANY long-only state, selling everything is compliant."""
        rng = random.Random(5)
        for k in range(200):
            p = self.w.profile(k)
            acct = Account(p.client_id, rng.uniform(0, 1e5))
            for a in rng.sample(self.w.assets, rng.randint(0, len(self.w.assets))):
                acct.holdings[a.asset_id] = rng.randint(1, 3000)
            nav = acct.nav(self.w.prices)
            wd = rng.uniform(0, 0.95) * nav
            orders = self.w.pm.plan_orders(p.client_id, 0, acct.cash, acct.holdings, self.w.prices, {}, set(), wd)
            d = self.w.compliance.review(p, acct.cash, dict(acct.holdings), orders, self.w.prices, 0, self.w.risk,
                                         frozenset(), wd)
            self.assertTrue(d.approved, d.violations)


class TestSoundnessFuzz(unittest.TestCase):
    """Property: approved batch + ANY realised slippage in [0, MAX] => compliant end state."""

    def test_approval_implies_compliance_under_adversarial_slippage(self):
        w = World(3)
        rng = random.Random(11)
        approved = 0
        for k in range(400):
            p = w.profile(k)
            acct = w.funded(p, rng.uniform(2e4, 5e6)) if rng.random() < 0.7 else Account(p.client_id, rng.uniform(2e4, 5e6))
            orders = []
            ok_assets = [a for a in w.assets if not buy_violations(a, p, frozenset())] or w.assets
            for _ in range(rng.randint(1, 6)):
                pool = ok_assets if rng.random() < 0.9 else w.assets   # mostly plausible, some hostile
                a = pool[rng.randrange(len(pool))]
                side = Side.SELL if (a.asset_id in acct.holdings and rng.random() < 0.5) else Side.BUY
                frac = rng.choice([0.01, 0.03, 0.08, 0.25])
                cap = acct.holdings.get(a.asset_id, 0) if side == Side.SELL else int(frac * acct.nav(w.prices) / w.prices[a.asset_id]) + 1
                w.pm._oid += 1
                orders.append(Order(f"F{k}-{w.pm._oid}", p.client_id, a.asset_id, side, rng.randint(1, max(cap, 1)), 0))
            wd = rng.choice([0.0, 0.0, rng.uniform(0, 0.3) * acct.nav(w.prices)])
            d = w.compliance.review(p, acct.cash, dict(acct.holdings), orders, w.prices, 0, w.risk, frozenset(), wd)
            if not d.approved:
                continue
            approved += 1
            with mock.patch.object(execmod, "slippage", lambda n, adv: rng.choice([0.0, MAX_SLIPPAGE, rng.uniform(0, MAX_SLIPPAGE)])):
                rep = w.execution.execute(acct, d.signed, w.prices, 0)
            self.assertEqual(rep.rejects, [])
            acct.cash -= wd
            self.assertEqual(w.compliance.check_state(p, acct.cash, acct.holdings, w.prices, w.risk), [])
        self.assertGreater(approved, 30)  # the property is not vacuous


class TestExecution(unittest.TestCase):
    def setUp(self):
        self.w = World(4)
        self.p = self.w.profile(1, risk_tolerance=4, max_position=FIRM_MAX_POSITION, restricted_issuers=frozenset(),
                                esg_exclusions=frozenset())
        self.acct = Account(self.p.client_id, 500_000.0)
        a = next(x for x in self.w.assets if not buy_violations(x, self.p, frozenset()))
        self.order = Order("E1", self.p.client_id, a.asset_id, Side.BUY, 10, 0)
        d = self.w.compliance.review(self.p, self.acct.cash, {}, [self.order], self.w.prices, 0, self.w.risk, frozenset())
        self.assertTrue(d.approved, d.violations)
        self.signed = d.signed

    def test_fills_once_then_rejects_double_fill(self):
        r1 = self.w.execution.execute(self.acct, self.signed, self.w.prices, 0)
        r2 = self.w.execution.execute(self.acct, self.signed, self.w.prices, 0)
        self.assertEqual(len(r1.fills), 1)
        self.assertEqual(r2.fills, [])
        self.assertEqual(r2.rejects[0][1], "DOUBLE-FILL")
        self.assertEqual(self.acct.holdings[self.order.asset_id], 10)

    def test_concurrent_duplicate_in_same_batch(self):
        r = self.w.execution.execute(self.acct, self.signed * 5, self.w.prices, 0)
        self.assertEqual(len(r.fills), 1)

    def test_tampered_forged_unsigned_stale_wrong_account(self):
        s = self.signed[0]
        cases = {
            "tamper": SignedOrder(replace(s.order, qty=10_000), s.decision_id, s.token),
            "forged": SignedOrder(replace(s.order, order_id="E2"), "D-X", "ab" * 32),
            "unsigned": SignedOrder(replace(s.order, order_id="E3"), "", ""),
        }
        for name, so in cases.items():
            r = self.w.execution.execute(self.acct, [so], self.w.prices, 0)
            self.assertEqual(r.fills, [], name)
            self.assertEqual(r.rejects[0][1], "BAD-TOKEN", name)
        self.assertEqual(self.w.execution.execute(self.acct, self.signed, self.w.prices, 1).rejects[0][1], "STALE")
        other = Account("SOMEONE-ELSE", 1e6)
        self.assertEqual(self.w.execution.execute(other, self.signed, self.w.prices, 0).rejects[0][1], "WRONG-ACCOUNT")

    def test_slippage_is_capped(self):
        for n in (0, 1e3, 1e7, 1e12):
            self.assertLessEqual(execmod.slippage(n, 1e6), MAX_SLIPPAGE)


if __name__ == "__main__":
    unittest.main()
