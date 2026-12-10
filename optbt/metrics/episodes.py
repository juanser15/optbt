"""SPY drawdown episodes and tail-hedge payoffs (the 2026-12-10 structures study conventions)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def episodes(spy_close: pd.Series, threshold: float = -0.10) -> pd.DataFrame:
    """Peak-to-trough drawdowns deeper than `threshold` on the given trading days. A peak starts a segment that lasts
    until the close regains it. hit10 = first day at or below the threshold, t63 = 63 trading days after the trough."""
    px = spy_close.astype(float)
    days = px.index
    seg = (px >= px.cummax()).cumsum()
    rows = []
    for _, g in px.groupby(seg):
        depth = g.min() / g.iloc[0] - 1
        if depth < threshold:
            p0, tr = g.index[0], g.idxmin()
            hit = g[g / g.iloc[0] - 1 <= threshold].index[0]
            ti = days.get_loc(tr)
            rows.append(dict(name=p0.strftime("%b-%y"), peak=p0, trough=tr, hit10=hit,
                             t63=days[min(ti + 63, len(days) - 1)], depth=float(depth)))
    return pd.DataFrame(rows, columns=["name", "peak", "trough", "hit10", "t63", "depth"])


def stress_mask(days: pd.DatetimeIndex, eps: pd.DataFrame) -> pd.Series:
    m = pd.Series(False, index=days)
    for e in eps.itertuples():
        m[e.peak:e.t63] = True
    return m


def calm_budget_k(daily_ret: pd.Series, eps: pd.DataFrame, budget: float = 0.01) -> float:
    """Scale k so the calm-period carry (mean daily return x 252 outside every [peak, trough + 63d]) is -budget."""
    calm = ~stress_mask(daily_ret.index, eps)
    carry = float(daily_ret[calm].mean() * 252)
    return budget / abs(carry)


def episode_payoff(cum: pd.Series, ep) -> float:
    """Cumulative return gained from the episode's peak to its trough (cum = cumulative sum of daily returns)."""
    return float(cum[ep.trough] - cum[ep.peak])
