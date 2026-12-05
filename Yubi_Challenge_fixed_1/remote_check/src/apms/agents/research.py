"""Research agent: online EWMA risk model + momentum signals (O(n^2) per day update)."""
from __future__ import annotations

import math
from typing import Dict, List

from ..config import TRADING_DAYS_PER_YEAR
from ..models import Asset, Bucket


class ResearchAgent:
    """Two EWMA covariance estimators (fast lambda=0.94 reacts to shocks, slow lambda=0.985
    remembers past stress). Risk is measured as the MAX of the two -> conservative."""

    def __init__(self, assets: List[Asset], cov_lambda: float = 0.985, mom_lambda: float = 0.985,
                 fast_lambda: float = 0.94):
        self.assets = assets
        self.ids = [a.asset_id for a in assets]
        self.index = {aid: i for i, aid in enumerate(self.ids)}
        n = len(assets)
        # Prior: model-implied diagonal so the estimator is defined from day one.
        self.cov_d = [[0.0] * n for _ in range(n)]
        for i, a in enumerate(assets):
            self.cov_d[i][i] = (a.ann_vol ** 2) / TRADING_DAYS_PER_YEAR
        self.fast_d = [row[:] for row in self.cov_d]
        self.mean_d = [0.0] * n
        self.flam = fast_lambda
        self.lam = cov_lambda
        self.mlam = mom_lambda
        self.n_obs = 0
        self._ann_cache = None

    def update(self, rets: Dict[str, float]) -> None:
        r = [rets[a] for a in self.ids]
        lam, ml, fl = self.lam, self.mlam, self.flam
        n = len(r)
        for i in range(n):
            ri = r[i]
            row = self.cov_d[i]
            for j in range(i, n):
                v = lam * row[j] + (1 - lam) * ri * r[j]
                row[j] = v
                self.cov_d[j][i] = v
                fv = fl * self.fast_d[i][j] + (1 - fl) * ri * r[j]
                self.fast_d[i][j] = fv
                self.fast_d[j][i] = fv
            self.mean_d[i] = ml * self.mean_d[i] + (1 - ml) * ri
        self.n_obs += 1
        self._ann_cache = None

    def cov_annual(self) -> List[List[float]]:
        return self.covs_annual()[0]

    def covs_annual(self) -> List[List[List[float]]]:
        if self._ann_cache is None:
            self._ann_cache = [[[x * TRADING_DAYS_PER_YEAR for x in row] for row in m] for m in (self.cov_d, self.fast_d)]
        return self._ann_cache

    def vol(self, aid: str) -> float:
        i = self.index[aid]
        return math.sqrt(max(self.cov_d[i][i], self.fast_d[i][i], 1e-12) * TRADING_DAYS_PER_YEAR)

    def signal(self, aid: str) -> float:
        """Annualised momentum Sharpe-like score, squashed to (-1, 1)."""
        i = self.index[aid]
        mu = self.mean_d[i] * TRADING_DAYS_PER_YEAR
        return math.tanh(mu / max(self.vol(aid), 1e-6))

    def bucket_signal(self, bucket: Bucket) -> float:
        xs = [self.signal(a.asset_id) for a in self.assets if a.bucket == bucket]
        return sum(xs) / len(xs) if xs else 0.0
