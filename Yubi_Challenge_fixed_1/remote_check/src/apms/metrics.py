"""Performance analytics on time-weighted (cash-flow-neutral) daily returns."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

from .config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


def perf_stats(rets: Sequence[float]) -> Dict[str, float]:
    n = len(rets)
    if n == 0:
        return {"total_return": 0.0, "cagr": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    idx, peak, mdd = 1.0, 1.0, 0.0
    for r in rets:
        idx *= 1 + r
        peak = max(peak, idx)
        mdd = max(mdd, 1 - idx / peak)
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / max(n - 1, 1)
    sd = math.sqrt(var)
    ann_vol = sd * math.sqrt(TRADING_DAYS_PER_YEAR)
    rf_d = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
    sharpe = (mean - rf_d) / sd * math.sqrt(TRADING_DAYS_PER_YEAR) if sd > 1e-12 else 0.0
    cagr = idx ** (TRADING_DAYS_PER_YEAR / n) - 1 if idx > 0 else -1.0
    return {"total_return": idx - 1, "cagr": cagr, "ann_vol": ann_vol, "sharpe": sharpe, "max_drawdown": mdd}


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
