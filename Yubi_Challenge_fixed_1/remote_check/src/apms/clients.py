"""Client book generation: KYC profiles, cash-flow schedules and life events.

Risk tolerance = min(willingness from a 10-question questionnaire, capacity for
loss from age/horizon) -- the standard two-axis suitability assessment.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Tuple

from .config import FIRM_MAX_POSITION
from .models import Asset, Bucket, ClientProfile
from .policy import ESG_SECTORS


@dataclass
class ClientPlan:
    profile: ClientProfile
    initial_nav: float
    deposits: Dict[int, float] = field(default_factory=dict)          # day -> amount
    withdrawals: Dict[int, float] = field(default_factory=dict)       # day -> fraction of NAV
    profile_changes: Dict[int, ClientProfile] = field(default_factory=dict)


def _capacity(age: int, horizon: float) -> int:
    cap = 5
    if horizon < 3:
        cap = 2
    elif horizon < 7:
        cap = 3
    elif horizon < 12:
        cap = 4
    if age >= 75:
        cap = min(cap, 2)
    elif age >= 65:
        cap = min(cap, 3)
    return cap


def make_profile(rng: random.Random, cid: str, assets: List[Asset]) -> ClientProfile:
    age = rng.randint(24, 82)
    horizon = max(1.0, min(35.0, (67 - age) + rng.gauss(0, 4))) if age < 65 else rng.uniform(1.5, 10)
    answers = [rng.randint(1, 5) for _ in range(10)]
    willingness = 1 + min(4, max(0, (sum(answers) - 10) * 5 // 41))
    tol = max(1, min(willingness, _capacity(age, horizon)))
    eq_issuers = [a.issuer for a in assets if a.bucket == Bucket.EQUITY]
    restricted = frozenset([rng.choice(eq_issuers)]) if rng.random() < 0.25 else frozenset()
    esg = frozenset(s for s in ESG_SECTORS if rng.random() < 0.25)
    return ClientProfile(
        client_id=cid, age=age, horizon_years=round(horizon, 2), risk_tolerance=tol,
        sophisticated=(tol >= 4 and rng.random() < 0.35),
        liquidity_need=round(rng.uniform(0.02, 0.06) + (0.06 if age >= 65 else 0.0), 4),
        max_position=min(FIRM_MAX_POSITION, rng.choice((0.10, 0.15, 0.20))),
        esg_exclusions=esg, restricted_issuers=restricted,
    )


def build_client_book(rng: random.Random, n: int, n_days: int, assets: List[Asset]) -> List[ClientPlan]:
    plans: List[ClientPlan] = []
    for i in range(n):
        p = make_profile(rng, f"C{i + 1:03d}", assets)
        plan = ClientPlan(profile=p, initial_nav=round(10 ** rng.uniform(4.7, 6.7), 2))
        # Regular flows: accumulators contribute, retirees draw down (monthly).
        for d in range(rng.randint(5, 25), n_days, 21):
            if p.age < 60 and rng.random() < 0.8:
                plan.deposits[d] = round(plan.initial_nav * rng.uniform(0.002, 0.01), 2)
            elif p.age >= 65:
                plan.withdrawals[d] = rng.uniform(0.003, 0.008)
        # Lumpy liquidity event (house purchase, medical bill...).
        if rng.random() < 0.2:
            plan.withdrawals[rng.randint(30, n_days - 1)] = rng.uniform(0.2, 0.7)
        # Life event: suitability downgrade (retirement, job loss) or new ESG preference.
        if rng.random() < 0.2:
            d = rng.randint(20, n_days - 1)
            new_tol = max(1, p.risk_tolerance - rng.randint(1, 2))
            plan.profile_changes[d] = replace(
                p, risk_tolerance=new_tol, horizon_years=max(1.0, p.horizon_years / 2),
                sophisticated=p.sophisticated and new_tol >= 4,
                liquidity_need=min(0.25, p.liquidity_need + 0.03),
            )
        elif rng.random() < 0.15:
            d = rng.randint(20, n_days - 1)
            plan.profile_changes[d] = replace(p, esg_exclusions=frozenset(ESG_SECTORS))
        plans.append(plan)
    return plans


class RestrictedListFeed:
    """Firm-wide no-buy list (e.g. MNPI / deal-team watch list) that changes over time."""

    def __init__(self, rng: random.Random, assets: List[Asset]):
        self.rng = rng
        self.issuers = sorted({a.issuer for a in assets if a.bucket in (Bucket.EQUITY, Bucket.FIXED_INCOME)})
        self.active: Dict[str, int] = {}
        self.history: List[Tuple[int, frozenset]] = []

    def update(self, day: int) -> frozenset:
        self.active = {k: v for k, v in self.active.items() if v > day}
        if self.rng.random() < 0.03:
            self.active[self.rng.choice(self.issuers)] = day + self.rng.randint(5, 40)
        snap = frozenset(self.active)
        self.history.append((day, snap))
        return snap
