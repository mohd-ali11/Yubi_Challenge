"""Portfolio agent: targets sit strictly inside every client limit; planner rounding is safe."""
import math
import random
import unittest
from dataclasses import replace

import tests  # noqa: F401
from apms.config import (COMMISSION_RATE, EQUITY_BUFFER, FIRM_MAX_ILLIQUID, MAX_SLIPPAGE, POSITION_BUFFER,
                         VOL_BUFFER)
from apms.models import Account, Side
from apms.policy import ESG_SECTORS, buy_violations
from tests.helpers import World


class TestTargets(unittest.TestCase):
    def test_targets_inside_buffered_limits_for_random_profiles(self):
        w = World(5)
        rng = random.Random(3)
        issuers = sorted({a.issuer for a in w.assets})
        for k in range(500):
            p = w.profile(k)
            restricted = frozenset(rng.sample(issuers, rng.randint(0, 6)))
            tw = w.pm.target(p, restricted, {}, tactical=rng.random() < 0.5)
            self.assertLessEqual(sum(tw.values()), 1 + 1e-9)
            self.assertGreaterEqual(1 - sum(tw.values()), p.liquidity_need)          # cash floor
            for aid, x in tw.items():
                a = w.by_id[aid]
                self.assertGreater(x, 0)
                self.assertLessEqual(x, p.max_position * POSITION_BUFFER + 1e-12)
                self.assertEqual(buy_violations(a, p, restricted), [], (aid, p))
            self.assertLessEqual(sum(x * w.by_id[a].equity_exposure for a, x in tw.items()), p.max_equity * EQUITY_BUFFER + 1e-9)
            self.assertLessEqual(sum(x for a, x in tw.items() if w.by_id[a].liquidity_tier >= 3), FIRM_MAX_ILLIQUID)
            self.assertLessEqual(w.pm.ex_ante_vol(tw), p.max_vol * VOL_BUFFER + 1e-9)

    def test_everything_excluded_degrades_to_cash(self):
        w = World(6)
        p = w.profile(0, risk_tolerance=1, esg_exclusions=frozenset(ESG_SECTORS + ("SOVEREIGN",)))
        tw = w.pm.target(p, frozenset(a.issuer for a in w.assets), {})
        self.assertEqual(tw, {})

    def test_no_buy_listed_holding_is_kept_not_increased(self):
        w = World(7)
        p = w.profile(1, risk_tolerance=5, sophisticated=True, horizon_years=25, esg_exclusions=frozenset(),
                      restricted_issuers=frozenset())
        acct = w.funded(p)
        aid = max(acct.holdings, key=lambda a: acct.holdings[a] * w.prices[a])
        restricted = frozenset([w.by_id[aid].issuer])
        cw = acct.weights(w.prices)
        tw = w.pm.target(p, restricted, cw)
        self.assertLessEqual(tw.get(aid, 0), cw[aid] + 1e-12)


class TestPlanner(unittest.TestCase):
    def test_rounding_and_budget(self):
        w = World(8)
        rng = random.Random(9)
        for k in range(300):
            p = w.profile(k)
            acct = Account(p.client_id, rng.uniform(1e3, 5e6))
            for a in rng.sample(w.assets, rng.randint(0, 8)):
                acct.holdings[a.asset_id] = rng.randint(1, 2000)
            tw = w.pm.target(p, frozenset(), acct.weights(w.prices))
            buyable = {a.asset_id for a in w.assets if rng.random() < 0.8}
            nav = acct.nav(w.prices)
            wd = rng.choice([0.0, rng.uniform(0, 0.5) * nav])
            orders = w.pm.plan_orders(p.client_id, 0, acct.cash, acct.holdings, w.prices, tw, buyable, wd,
                                      required_cash_frac=p.liquidity_need)
            ids = [o.order_id for o in orders]
            self.assertEqual(len(ids), len(set(ids)))
            wc = acct.cash - wd
            for o in orders:
                self.assertIsInstance(o.qty, int)
                self.assertGreater(o.qty, 0)
                px = w.prices[o.asset_id]
                if o.side == Side.SELL:
                    self.assertLessEqual(o.qty, acct.holdings[o.asset_id])
                    remaining = acct.holdings[o.asset_id] - o.qty
                    self.assertLessEqual(remaining * px, tw.get(o.asset_id, 0) * max(nav - wd, 0) + 1e-6)
                    wc += o.qty * px * (1 - MAX_SLIPPAGE) * (1 - COMMISSION_RATE)
                else:
                    self.assertIn(o.asset_id, buyable)
                    wc -= o.qty * px * (1 + MAX_SLIPPAGE) * (1 + COMMISSION_RATE)
            if any(o.side == Side.BUY for o in orders):
                self.assertGreaterEqual(wc, p.liquidity_need * max(nav - wd, 0) - 1e-6)


if __name__ == "__main__":
    unittest.main()
