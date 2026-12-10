"""Circular moving-block bootstrap for differences of a statistic between two paired daily return series."""
from __future__ import annotations

import numpy as np
import pandas as pd


def block_bootstrap_diff(a: pd.Series, b: pd.Series, stat, block: int = 21, n: int = 2000, seed: int = 0,
                         alpha: float = 0.05) -> dict:
    """stat(a) - stat(b) on common days, with a (1-alpha) percentile CI from n resamples of circular blocks of
    `block` days (the same days drawn for both series, so their correlation is kept). p_le_0 = share of resampled
    differences <= 0."""
    common = a.dropna().index.intersection(b.dropna().index)
    x, y = a.reindex(common).to_numpy(float), b.reindex(common).to_numpy(float)
    L = len(x)
    point = float(stat(x) - stat(y))
    rng = np.random.default_rng(seed)
    nb = -(-L // block)
    starts = rng.integers(0, L, size=(n, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % L).reshape(n, nb * block)[:, :L]
    d = np.array([stat(x[i]) - stat(y[i]) for i in idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return dict(point=point, lo=float(lo), hi=float(hi), p_le_0=float((d <= 0).mean()), n_days=int(L), block=block,
                n=n, seed=seed)
