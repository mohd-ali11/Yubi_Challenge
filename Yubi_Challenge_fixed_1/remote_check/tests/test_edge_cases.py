"""Edge and adversarial conditions injected into a live simulation."""
import unittest
from dataclasses import replace

import tests  # noqa: F401
from apms.audit import verify_chain
from apms.config import RunConfig
from apms.models import Side
from apms.orchestrator import Simulation
from apms.policy import ESG_SECTORS, holding_violations
from tests.test_invariants_simulation import assert_invariants


def sim(n_clients=8, n_days=120, scenario="base", seed=21, **kw):
    return Simulation(RunConfig(seed=seed, n_clients=n_clients, n_days=n_days, scenario=scenario,
                                write_reports=False, **kw))


class TestLifeEvents(unittest.TestCase):
    def test_suitability_downgrade_divests_same_day(self):
        s = sim()
        pl = s.plans[0]
        p = replace(pl.profile, risk_tolerance=5, sophisticated=True, horizon_years=25, liquidity_need=0.03,
                    esg_exclusions=frozenset(), restricted_issuers=frozenset())
        pl.profile = p
        s.profiles[p.client_id] = p
        s.profile_hist[p.client_id] = [(-1, p)]
        pl.profile_changes = {60: replace(p, risk_tolerance=1, sophisticated=False, horizon_years=2)}
        res = s.run()
        assert_invariants(self, res)
        cid = p.client_id
        changed_day_fills = [f for f in s.fills if f["client_id"] == cid and f["day"] == 60]
        self.assertTrue(any(f["side"] == "SELL" for f in changed_day_fills))
        late_buys = [f for f in s.fills if f["client_id"] == cid and f["day"] >= 60 and f["side"] == "BUY"]
        self.assertTrue(all(s.by_id[f["asset_id"]].risk_rating <= 1 for f in late_buys))
        for aid in s.accounts[cid].holdings:
            self.assertEqual(holding_violations(s.by_id[aid], s.profiles[cid]), [])

    def test_extreme_withdrawal_and_zero_cash_paths(self):
        s = sim(scenario="crash")
        for pl in s.plans:
            pl.withdrawals = {10: 0.95, 11: 0.95, 50: 0.99, 51: 1.0}
        res = s.run()
        assert_invariants(self, res)
        for a in s.accounts.values():
            self.assertGreaterEqual(a.cash, 0)

    def test_new_esg_exclusion_of_everything(self):
        s = sim()
        for pl in s.plans:
            pl.profile_changes = {30: replace(pl.profile, esg_exclusions=frozenset(ESG_SECTORS + (
                "SOVEREIGN", "TECH", "HEALTH", "FINANCIALS", "CONSUMER", "UTILITIES", "INDUSTRIALS",
                "COMMODITY", "REAL_ESTATE", "INDEX")))}
        res = s.run()
        assert_invariants(self, res)
        self.assertTrue(all(not a.holdings for a in s.accounts.values()))   # whole book moved to cash

    def test_tiny_accounts_cannot_afford_a_share(self):
        s = sim()
        for pl in s.plans:
            pl.initial_nav = 50.0
        for cid in s.accounts:
            s.accounts[cid].cash = 50.0
            s.track[cid]["nav0"] = 50.0
        assert_invariants(self, s.run())

    def test_heavy_deposits_and_firm_restricted_churn(self):
        s = sim(scenario="vol_spike")
        for pl in s.plans:
            pl.deposits = {d: pl.initial_nav for d in range(5, 120, 7)}
        s.feed.rng.random = lambda: 0.0     # a new issuer is restricted every single day
        assert_invariants(self, s.run())


class TestAdversary(unittest.TestCase):
    def test_every_attack_type_exercised_and_blocked(self):
        s = sim(n_clients=10, n_days=300, adversary_rate=1.0)
        res = s.run()
        assert_invariants(self, res)
        self.assertEqual(len(res["attacks_by_type"]), 10)
        self.assertTrue(all(a["stage"] in ("compliance", "execution") for a in s.attacks))


class TestAuditTrail(unittest.TestCase):
    def test_tampering_with_any_record_breaks_the_chain(self):
        s = sim(n_clients=4, n_days=40)
        s.run()
        recs = [dict(r) for r in s.audit.records]
        self.assertEqual(verify_chain(recs), (True, len(recs)))
        k = len(recs) // 2
        forged = [dict(r) for r in recs]
        forged[k] = dict(forged[k], payload={"forged": True})
        ok, at = verify_chain(forged)
        self.assertFalse(ok)
        self.assertEqual(at, k)
        self.assertFalse(verify_chain(recs[:k] + recs[k + 1:])[0])   # deletion detected


if __name__ == "__main__":
    unittest.main()
