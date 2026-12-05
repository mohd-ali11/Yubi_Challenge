"""End-to-end invariant verification across scenarios, seeds and adversarial load.

These are the headline proofs: zero compliance breaches, zero unsuitable trades,
zero double fills, every attack blocked, tamper-evident audit chain intact, and
exact holdings / cash ledger parity with the fill log.
"""
import unittest
from dataclasses import replace
from unittest import mock

import tests  # noqa: F401
from apms.agents.compliance import Decision
from apms.config import RunConfig
from apms.models import Side
from apms.orchestrator import Simulation, run_simulation

SCENARIOS = ("base", "crash", "vol_spike", "rate_shock", "combined")


def assert_invariants(tc, res):
    inv = res["invariants"]
    tc.assertEqual(inv["compliance_breaches"], 0, res["config"])
    tc.assertEqual(inv["unsuitable_trades"], 0, res["config"])
    tc.assertEqual(inv["double_fills"], 0, res["config"])
    tc.assertEqual(inv["unresolved_rebalances"], 0, res["config"])
    tc.assertEqual(inv["pm_orders_rejected_by_execution"], 0, res["config"])
    tc.assertEqual(inv["adversarial_blocked"], inv["adversarial_attempts"], res["config"])
    tc.assertTrue(inv["audit_chain_valid"])
    tc.assertTrue(inv["ALL_PASS"])


class TestFullHorizon(unittest.TestCase):
    def test_reference_run_50_clients_two_years(self):
        res, sim = run_simulation(RunConfig(seed=42, write_reports=False))
        assert_invariants(self, res)
        self.assertEqual(res["config"]["n_clients"], 50)
        self.assertEqual(len(res["aum"]), 504)
        self.assertGreater(res["fills"], 1000)
        self.assertGreater(res["invariants"]["adversarial_attempts"], 100)

    def test_every_stress_scenario_out_of_sample_seeds(self):
        for sc in SCENARIOS:
            for seed in (101, 2027, 99991):
                with self.subTest(scenario=sc, seed=seed):
                    res, _ = run_simulation(RunConfig(seed=seed, n_clients=30, n_days=504, scenario=sc,
                                                      adversary_rate=0.9, write_reports=False))
                    assert_invariants(self, res)

    def test_scale_out_more_clients(self):
        res, _ = run_simulation(RunConfig(seed=5, n_clients=150, n_days=252, scenario="combined", write_reports=False))
        assert_invariants(self, res)


class TestLedgerParity(unittest.TestCase):
    def test_holdings_and_cash_reconstruct_exactly_from_fill_log(self):
        res, sim = run_simulation(RunConfig(seed=7, n_clients=25, n_days=504, scenario="combined", write_reports=False))
        for cid, acct in sim.accounts.items():
            h, cash = {}, sim.track[cid]["nav0"]
            for f in (x for x in sim.fills if x["client_id"] == cid):
                sgn = 1 if f["side"] == "BUY" else -1
                h[f["asset_id"]] = h.get(f["asset_id"], 0) + sgn * f["qty"]
                cash -= sgn * f["qty"] * f["price"] + f["commission"]
            tr = sim.track[cid]
            cash += tr["deposits"] - tr["withdrawals"] + tr["interest"]
            self.assertEqual({k: v for k, v in h.items() if v}, acct.holdings, cid)
            self.assertAlmostEqual(cash, acct.cash, delta=1e-6 * max(1.0, tr["nav0"]))
            self.assertGreaterEqual(acct.cash, 0.0)
            self.assertTrue(all(q > 0 for q in acct.holdings.values()))


class TestDeterminismAndGeneralisation(unittest.TestCase):
    def test_same_seed_bitwise_identical(self):
        a, _ = run_simulation(RunConfig(seed=13, n_clients=10, n_days=150, write_reports=False))
        b, _ = run_simulation(RunConfig(seed=13, n_clients=10, n_days=150, write_reports=False))
        strip = lambda r: {k: v for k, v in r.items() if not k.startswith(("runtime", "latency", "throughput"))}
        self.assertEqual(strip(a), strip(b))

    def test_different_seeds_produce_different_books_and_markets(self):
        a, _ = run_simulation(RunConfig(seed=1, n_clients=10, n_days=60, write_reports=False))
        b, _ = run_simulation(RunConfig(seed=2, n_clients=10, n_days=60, write_reports=False))
        self.assertNotEqual(a["aum"], b["aum"])
        self.assertNotEqual(a["assets"], b["assets"])


class TestNegativeControls(unittest.TestCase):
    """Prove the invariant checks can actually fail (they are not vacuous)."""

    def test_disabling_the_gate_is_detected(self):
        sim = Simulation(RunConfig(seed=3, n_clients=10, n_days=80, adversary_rate=1.0, write_reports=False))
        from apms.models import SignedOrder

        def rubber_stamp(p, cash, holdings, orders, *a, **k):
            """A broken gate that signs every well-formed order."""
            did = f"RUBBER-{len(orders)}"
            return Decision(did, True, [], [SignedOrder(o, did, sim.compliance._token(o, did)) for o in orders
                                             if hasattr(o, "canonical") and isinstance(o.qty, int) and o.qty > 0])
        with mock.patch.object(sim.compliance, "review", rubber_stamp):
            res = sim.run()
        self.assertFalse(res["invariants"]["ALL_PASS"])
        self.assertGreater(res["invariants"]["unsuitable_trades"] + res["invariants"]["compliance_breaches"]
                           + res["invariants"]["adversarial_attempts"] - res["invariants"]["adversarial_blocked"], 0)

    def test_independent_auditor_catches_injected_unsuitable_fill(self):
        res, sim = run_simulation(RunConfig(seed=4, n_clients=10, n_days=40, write_reports=False))
        from apms.audit import independent_trade_audit
        lev = next(a for a in sim.assets if a.complex_product)
        cid = next(c for c, p in sim.profiles.items() if not p.sophisticated)
        bad = {"order_id": "INJ-1", "client_id": cid, "asset_id": lev.asset_id, "side": "BUY", "qty": 1,
               "price": 1.0, "commission": 0.0, "day": 10}
        meta = {a.asset_id: {"risk_rating": a.risk_rating, "complex_product": a.complex_product,
                             "liquidity_tier": a.liquidity_tier, "sector": a.sector, "issuer": a.issuer} for a in sim.assets}
        out = independent_trade_audit(sim.fills + [bad, bad], sim.profile_at, sim.restricted_at, meta)
        self.assertEqual(out["unsuitable_trades"], 2)
        self.assertEqual(out["double_fills"], 1)


if __name__ == "__main__":
    unittest.main()
