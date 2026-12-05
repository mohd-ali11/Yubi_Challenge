"""Synthetic investable universe + regime-switching multi-factor market simulator.

The market is *streamed* one day at a time, so no agent can look ahead. Asset risk
ratings are derived from modelled volatility, not assigned by hand.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from .linalg import cholesky, lower_matvec
from .models import Asset, Bucket

FACTORS = ("EQ", "RATES", "CREDIT", "CMDTY")
SQ = math.sqrt(TRADING_DAYS_PER_YEAR)

# Factor vols/drifts (annualised) and correlations per regime.
_CALM_VOL = (0.15, 0.05, 0.04, 0.15)
_STRESS_VOL_MULT = 2.3
_CALM_DRIFT = (0.08, 0.0, 0.005, 0.02)
_STRESS_DRIFT = (-0.30, 0.04, -0.10, 0.0)
_CALM_CORR = (
    (1.0, -0.1, 0.5, 0.2),
    (-0.1, 1.0, 0.2, 0.0),
    (0.5, 0.2, 1.0, 0.2),
    (0.2, 0.0, 0.2, 1.0),
)
_STRESS_CORR = (
    (1.0, -0.3, 0.8, 0.4),
    (-0.3, 1.0, -0.1, 0.1),
    (0.8, -0.1, 1.0, 0.4),
    (0.4, 0.1, 0.4, 1.0),
)

# Class templates: (prefix, bucket, loadings, idio annual vol, carry, liquidity tier, complex, equity exposure, sectors)
_EQ_SECTORS = ("TECH", "HEALTH", "FINANCIALS", "CONSUMER", "UTILITIES", "ENERGY", "TOBACCO", "DEFENSE", "GAMBLING", "INDUSTRIALS")
CLASS_TEMPLATES = (
    ("TBILL", Bucket.CASH_LIKE, (0.0, 0.12, 0.0, 0.0), 0.004, 0.030, 1, False, 0.0, ("SOVEREIGN",)),
    ("GOVT", Bucket.FIXED_INCOME, (0.0, 1.0, 0.0, 0.0), 0.010, 0.035, 1, False, 0.0, ("SOVEREIGN",)),
    ("CORP", Bucket.FIXED_INCOME, (0.0, 0.8, 0.5, 0.0), 0.020, 0.045, 1, False, 0.0, ("FINANCIALS", "INDUSTRIALS", "ENERGY", "UTILITIES")),
    ("HY", Bucket.FIXED_INCOME, (0.25, 0.3, 1.3, 0.0), 0.040, 0.060, 2, False, 0.0, ("ENERGY", "CONSUMER", "INDUSTRIALS", "GAMBLING")),
    ("EQL", Bucket.EQUITY, (1.0, 0.0, 0.0, 0.0), 0.12, 0.010, 1, False, 1.0, _EQ_SECTORS),
    ("EQS", Bucket.EQUITY, (1.3, 0.0, 0.1, 0.0), 0.20, 0.015, 2, False, 1.0, _EQ_SECTORS),
    ("EQI", Bucket.EQUITY, (0.9, 0.0, 0.0, 0.1), 0.12, 0.005, 1, False, 1.0, _EQ_SECTORS),
    ("EQEM", Bucket.EQUITY, (1.1, 0.0, 0.1, 0.35), 0.18, 0.015, 2, False, 1.0, _EQ_SECTORS),
    ("GOLD", Bucket.REAL, (0.0, 0.2, 0.0, 1.0), 0.06, 0.000, 1, False, 0.0, ("COMMODITY",)),
    ("REIT", Bucket.REAL, (0.7, 0.5, 0.0, 0.0), 0.12, 0.020, 1, False, 0.5, ("REAL_ESTATE",)),
    ("LEVEQ", Bucket.ALTERNATIVE, (2.0, 0.0, 0.0, 0.0), 0.02, -0.010, 1, True, 2.0, ("INDEX",)),
    ("PCRED", Bucket.ALTERNATIVE, (0.1, 0.3, 0.6, 0.0), 0.025, 0.070, 3, False, 0.0, ("FINANCIALS",)),
)


def rating_from_vol(v: float) -> int:
    for r, thr in enumerate((0.03, 0.07, 0.13, 0.20), start=1):
        if v <= thr:
            return r
    return 5


def _cov(vol, corr):
    n = len(vol)
    return [[vol[i] * vol[j] * corr[i][j] for j in range(n)] for i in range(n)]


def build_universe(rng: random.Random, per_class: int = 2) -> List[Asset]:
    calm_cov_ann = _cov(_CALM_VOL, _CALM_CORR)
    assets: List[Asset] = []
    for prefix, bucket, base_load, idio, carry, tier, cplx, eqx, sectors in CLASS_TEMPLATES:
        n = 1 if prefix in ("TBILL", "LEVEQ", "PCRED", "GOLD") else per_class
        for k in range(n):
            jitter = 0.85 + 0.3 * rng.random()
            load = tuple(round(b * jitter, 4) for b in base_load)
            idio_ann = idio * (0.8 + 0.4 * rng.random())
            sys_var = sum(load[i] * load[j] * calm_cov_ann[i][j] for i in range(4) for j in range(4))
            ann_vol = math.sqrt(sys_var + idio_ann ** 2)
            sector = sectors[rng.randrange(len(sectors))]
            aid = f"{prefix}-{k + 1:02d}"
            assets.append(Asset(
                asset_id=aid, asset_class=prefix, bucket=bucket, issuer=f"ISS-{aid}", sector=sector,
                risk_rating=rating_from_vol(ann_vol), complex_product=cplx, liquidity_tier=tier,
                equity_exposure=eqx, ann_vol=ann_vol, loadings=load, idio_vol=idio_ann / SQ,
                carry=carry + rng.gauss(0, 0.005), adv_usd=10 ** rng.uniform(6.5, 8.5),
            ))
    return assets


@dataclass
class ShockEvent:
    day: int
    factor_shock: Tuple[float, float, float, float]
    force_stress_days: int = 0


def scenario_events(name: str, n_days: int, rng: random.Random) -> List[ShockEvent]:
    """Stress overlays. Timing is randomised from the seed (no fixed calendar)."""
    ev: List[ShockEvent] = []
    if name in ("crash", "combined"):
        d = rng.randint(n_days // 4, n_days // 2)
        ev.append(ShockEvent(d, (-0.22, 0.02, -0.06, -0.05), force_stress_days=60))
    if name in ("vol_spike", "combined"):
        d = rng.randint(n_days // 3, 2 * n_days // 3)
        ev.append(ShockEvent(d, (-0.05, 0.0, -0.02, 0.0), force_stress_days=120))
    if name in ("rate_shock", "combined"):
        d = rng.randint(n_days // 5, 4 * n_days // 5)
        ev.append(ShockEvent(d, (-0.04, -0.09, -0.05, 0.03), force_stress_days=20))
    return ev


class Market:
    """Streams daily close prices. Regime is a 2-state Markov chain."""

    def __init__(self, assets: List[Asset], rng: random.Random, scenario: str = "base", n_days: int = 504):
        self.assets = assets
        self.rng = rng
        self.stress = False
        self.stress_lock = 0
        self.day = -1
        self.prices: Dict[str, float] = {a.asset_id: round(rng.uniform(20, 400), 2) for a in assets}
        self._L = {
            False: cholesky(_cov([v / SQ for v in _CALM_VOL], _CALM_CORR)),
            True: cholesky(_cov([v * _STRESS_VOL_MULT / SQ for v in _CALM_VOL], _STRESS_CORR)),
        }
        self.events = {e.day: e for e in scenario_events(scenario, n_days, rng)}
        self.regime_history: List[bool] = []

    def step(self, apply_events: bool = True) -> Tuple[Dict[str, float], Dict[str, float]]:
        self.day += 1
        rng = self.rng
        if self.stress_lock > 0:
            self.stress_lock -= 1
            self.stress = True
        elif self.stress:
            self.stress = rng.random() > 1 / 40
        else:
            self.stress = rng.random() < 1 / 250
        drift = _STRESS_DRIFT if self.stress else _CALM_DRIFT
        z = [rng.gauss(0, 1) for _ in FACTORS]
        f = lower_matvec(self._L[self.stress], z)
        f = [f[i] + drift[i] / TRADING_DAYS_PER_YEAR for i in range(4)]
        ev = self.events.get(self.day) if apply_events else None
        if ev:
            f = [f[i] + ev.factor_shock[i] for i in range(4)]
            self.stress_lock = ev.force_stress_days
        rets: Dict[str, float] = {}
        for a in self.assets:
            r = sum(a.loadings[i] * f[i] for i in range(4)) + a.carry / TRADING_DAYS_PER_YEAR
            r += a.idio_vol * rng.gauss(0, 1)
            r = max(r, -0.95)
            rets[a.asset_id] = r
            self.prices[a.asset_id] = max(self.prices[a.asset_id] * (1 + r), 0.01)
        self.regime_history.append(self.stress)
        return dict(self.prices), rets


DAILY_RF = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
