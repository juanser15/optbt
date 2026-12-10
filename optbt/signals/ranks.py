"""Trailing percentile ranks (no look-ahead: the window ends before the current value)."""
from __future__ import annotations

import numba
import numpy as np
import pandas as pd


@numba.njit(cache=True)
def _rank(v, n, min_n):
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            continue
        cnt = 0
        below = 0
        for j in range(max(0, i - n), i):
            if np.isfinite(v[j]):
                cnt += 1
                if v[j] < v[i]:
                    below += 1
        if cnt >= min_n:
            out[i] = below / cnt
    return out


def trailing_rank(s: pd.Series, n: int = 504, min_n: int = 252) -> pd.Series:
    """Share of the previous n observations (finite ones, at least min_n) strictly below the current value."""
    return pd.Series(_rank(s.to_numpy(np.float64), n, min_n), index=s.index, name=s.name)


def tercile(r) -> int:
    """0 below 1/3, 2 above 2/3, else 1; a missing rank is the middle bucket."""
    if r is None or not np.isfinite(r):
        return 1
    return 0 if r < 1 / 3 else (2 if r > 2 / 3 else 1)
