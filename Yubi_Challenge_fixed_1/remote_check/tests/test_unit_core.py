"""Unit tests: numerical kernels, suitability policy, market/universe generation."""
import math
import random
import unittest
from dataclasses import replace

import tests  # noqa: F401  (puts src/ on sys.path for bare unittest)
from apms.linalg import cholesky, lower_matvec, percentile, quad_form, water_fill
from apms.market import Market, build_universe, rating_from_vol
from apms.models import Bucket
from apms.policy import buy_violations, holding_violations
from tests.helpers import World


class TestLinalg(unittest.TestCase):
    def test_water_fill_conserves_budget_and_respects_cap(self):
        rng = random.Random(1)
        for _ in range(2000):
            n = rng.randint(1, 12)
            scores = {f"a{i}": rng.random() * 10 + 1e-3 for i in range(n)}
            budget, cap = rng.random(), rng.uniform(0.01, 0.5)
            alloc, left = water_fill(scores, budget, cap)
            self.assertAlmostEqual(sum(alloc.values()) + left, budget, places=12)
            self.assertTrue(all(0 <= x <= cap + 1e-12 for x in alloc.values()))
            if left > 1e-12:  # leftover only when every line is at the cap
                self.assertTrue(all(abs(x - cap) < 1e-12 for x in alloc.values()))

    def test_water_fill_degenerate(self):
        self.assertEqual(water_fill({}, 0.5, 0.1), ({}, 0.5))
        alloc, left = water_fill({"a": 1.0}, 0.0, 0.1)
        self.assertEqual((alloc["a"], left), (0.0, 0.0))

    def test_cholesky_reconstructs(self):
        a = [[4.0, 2.0, 0.6], [2.0, 2.0, 0.5], [0.6, 0.5, 3.0]]
        L = cholesky(a)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(sum(L[i][k] * L[j][k] for k in range(3)), a[i][j], places=12)
        self.assertEqual(lower_matvec(L, [1, 0, 0])[0], L[0][0])
        with self.assertRaises(ValueError):
            cholesky([[1.0, 2.0], [2.0, 1.0]])

    def test_quad_form_and_percentile(self):
        cov = [[0.04, 0.01], [0.01, 0.09]]
        self.assertAlmostEqual(quad_form({0: 0.5, 1: 0.5}, cov), 0.25 * 0.04 + 0.25 * 0.09 + 2 * 0.25 * 0.01)
        self.assertEqual(percentile([1, 2, 3, 4, 5], 0.5), 3)
        self.assertEqual(percentile([], 0.9), 0.0)


class TestUniverseAndMarket(unittest.TestCase):
    def test_ratings_derived_from_vol_not_assigned(self):
        for seed in range(5):
            for a in build_universe(random.Random(seed)):
                self.assertEqual(a.risk_rating, rating_from_vol(a.ann_vol))
        self.assertEqual([rating_from_vol(v) for v in (0.01, 0.05, 0.1, 0.15, 0.4)], [1, 2, 3, 4, 5])

    def test_market_streams_positive_prices_and_is_deterministic(self):
        assets = build_universe(random.Random(3))
        m1, m2 = Market(assets, random.Random(9), "combined"), Market(assets, random.Random(9), "combined")
        for _ in range(504):
            p1, _ = m1.step()
            p2, _ = m2.step()
            self.assertEqual(p1, p2)
            self.assertTrue(all(x > 0 and math.isfinite(x) for x in p1.values()))

    def test_universe_has_every_bucket(self):
        buckets = {a.bucket for a in build_universe(random.Random(0))}
        self.assertEqual(buckets, set(Bucket))


class TestSuitabilityPolicy(unittest.TestCase):
    def setUp(self):
        self.w = World(1, warm=5)

    def test_risk_rating_gate(self):
        p = self.w.profile(risk_tolerance=2, sophisticated=False)
        for a in self.w.assets:
            self.assertEqual("SUIT-RISK" in holding_violations(a, p), a.risk_rating > 2)

    def test_complex_requires_sophisticated(self):
        lev = next(a for a in self.w.assets if a.complex_product)
        p = self.w.profile(risk_tolerance=5, sophisticated=False)
        self.assertIn("SUIT-COMPLEX", holding_violations(lev, p))
        self.assertNotIn("SUIT-COMPLEX", holding_violations(lev, replace(p, sophisticated=True)))

    def test_illiquid_requires_long_horizon(self):
        ill = next(a for a in self.w.assets if a.liquidity_tier >= 3)
        p = self.w.profile(risk_tolerance=5, horizon_years=3.0, liquidity_need=0.05)
        self.assertIn("SUIT-LIQUIDITY", holding_violations(ill, p))
        self.assertNotIn("SUIT-LIQUIDITY", holding_violations(ill, replace(p, horizon_years=10)))

    def test_esg_and_restricted(self):
        a = self.w.assets[5]
        p = self.w.profile(risk_tolerance=5, esg_exclusions=frozenset([a.sector]), restricted_issuers=frozenset())
        self.assertIn("ESG-EXCLUDED", buy_violations(a, p, frozenset()))
        p2 = replace(p, esg_exclusions=frozenset(), restricted_issuers=frozenset([a.issuer]))
        self.assertIn("RESTRICTED-CLIENT", buy_violations(a, p2, frozenset()))
        self.assertIn("RESTRICTED-FIRM", buy_violations(a, replace(p2, restricted_issuers=frozenset()), frozenset([a.issuer])))
        # no-buy lists do not force divestment
        self.assertNotIn("RESTRICTED-CLIENT", holding_violations(a, p2))


if __name__ == "__main__":
    unittest.main()
