"""Small dependency-free numerical kernels (n <= ~50, so O(n^2) pure Python is fine)."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def cholesky(a: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                v = a[i][i] - s
                if v <= 0:
                    raise ValueError("matrix not positive definite")
                L[i][j] = math.sqrt(v)
            else:
                L[i][j] = (a[i][j] - s) / L[j][j]
    return L


def lower_matvec(L: Sequence[Sequence[float]], z: Sequence[float]) -> List[float]:
    return [sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(len(L))]


def quad_form(w: Dict[int, float], cov: Sequence[Sequence[float]]) -> float:
    """w' S w for a sparse weight vector keyed by matrix index."""
    items = [(i, x) for i, x in w.items() if x]
    total = 0.0
    for i, xi in items:
        row = cov[i]
        for j, xj in items:
            total += xi * xj * row[j]
    return max(total, 0.0)


def water_fill(scores: Dict[str, float], budget: float, cap: float) -> Tuple[Dict[str, float], float]:
    """Allocate `budget` proportionally to `scores` with every allocation <= cap.

    Returns (allocation, leftover). Exact: sum(allocation) + leftover == budget and no
    allocation exceeds cap. Iterates at most len(scores) times.
    """
    alloc = {k: 0.0 for k in scores}
    if budget <= 0 or not scores:
        return alloc, max(budget, 0.0)
    free = {k: s for k, s in scores.items() if s > 0}
    remaining = budget
    while free and remaining > 1e-15:
        tot = sum(free.values())
        capped = []
        for k, s in free.items():
            room = cap - alloc[k]
            share = remaining * s / tot
            if share >= room:
                capped.append(k)
        if not capped:
            for k, s in free.items():
                alloc[k] += remaining * s / tot
            remaining = 0.0
            break
        for k in capped:
            remaining -= cap - alloc[k]
            alloc[k] = cap
            del free[k]
    return alloc, max(remaining, 0.0)


def percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
