"""Shared fixtures for the test-suite (stdlib only)."""
from __future__ import annotations

import hashlib
import random
from dataclasses import replace

from apms.agents.compliance import ComplianceAgent, RiskView
from apms.agents.execution import ExecutionAgent
from apms.agents.portfolio import PortfolioAgent
from apms.agents.research import ResearchAgent
from apms.clients import make_profile
from apms.market import Market, build_universe
from apms.models import Account, ClientProfile


class World:
    """A small, fully wired agent stack with a warmed-up risk model."""

    def __init__(self, seed: int = 0, warm: int = 150):
        self.rng = random.Random(seed)
        self.assets = build_universe(random.Random(f"u{seed}"), 2)
        self.by_id = {a.asset_id: a for a in self.assets}
        self.market = Market(self.assets, random.Random(f"m{seed}"))
        self.research = ResearchAgent(self.assets)
        prices = None
        for _ in range(warm):
            prices, r = self.market.step(apply_events=False)
            self.research.update(r)
        self.prices = prices
        self.compliance = ComplianceAgent(self.assets, hashlib.sha256(b"test").digest())
        self.execution = ExecutionAgent(self.assets, self.compliance.verify)
        self.pm = PortfolioAgent(self.assets, self.research)
        self.day = 0

    @property
    def risk(self) -> RiskView:
        return RiskView(self.research.covs_annual(), self.research.index)

    def profile(self, i: int = 0, **kw) -> ClientProfile:
        p = make_profile(random.Random(f"p{i}"), f"T{i:03d}", self.assets)
        return replace(p, **kw) if kw else p

    def funded(self, p: ClientProfile, nav: float = 1_000_000.0, restricted=frozenset()) -> Account:
        """An account invested at its PM target through the real gate + execution."""
        acct = Account(p.client_id, nav)
        tw = self.pm.target(p, restricted, {})
        buyable = {a.asset_id for a in self.assets}
        orders = self.pm.plan_orders(p.client_id, self.day, acct.cash, acct.holdings, self.prices, tw, buyable,
                                     required_cash_frac=p.liquidity_need + 0.002)
        d = self.compliance.review(p, acct.cash, dict(acct.holdings), orders, self.prices, self.day, self.risk, restricted)
        assert d.approved, d.violations
        self.execution.execute(acct, d.signed, self.prices, self.day)
        return acct
