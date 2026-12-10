"""Stock delta hedge. Shares signed (+ long), spot in $/share, r continuous annual, dt in years of 365 days."""
from __future__ import annotations

import numpy as np

from optbt.engine.costs import stock_cost
from optbt.spec.strategy import Costs

MIN_TRADE = 1e-9  # shares: smaller changes are not traded


def hedge_step(h_prev: float, target: float, rebalance: bool, S_prev: float, S: float, div: float, r: float,
               dt: float, spot_spread: float, costs: Costs) -> tuple[float, float, float]:
    """Carry h_prev over (prev, now]: price move, dividends paid on short stock (received on long), financing at r.
    Then, if rebalance, trade to target. Returns (h, stk_pnl, stk_cost)."""
    pnl = h_prev * (S - S_prev) - h_prev * div - h_prev * S_prev * r * dt
    if not rebalance:
        return h_prev, pnl, 0.0
    chg = abs(target - h_prev)
    return target, pnl, (stock_cost(target - h_prev, spot_spread, costs) if chg > MIN_TRADE else 0.0)


def run_hedge(book_delta: np.ndarray, spot: np.ndarray, spot_spread: np.ndarray, times: np.ndarray, rates: np.ndarray,
              divs: np.ndarray, rebalance: np.ndarray, costs: Costs, i0: int, i1: int):
    """Hedge pass over calendar positions [i0, i1]. Snapshots without a spot are skipped (h carried across).
    book_delta in shares; returns (h, stk_pnl, stk_cost, n_rebalances) arrays over the full calendar."""
    n = len(spot)
    h_arr, pnl_arr, cost_arr = np.zeros(n), np.zeros(n), np.zeros(n)
    h, S_prev, t_prev, nreb, div_acc = 0.0, np.nan, None, 0, 0.0
    for i in range(i0, i1 + 1):
        div_acc += divs[i]
        S = spot[i]
        if not np.isfinite(S):
            h_arr[i] = h
            continue
        if t_prev is None:
            S_prev, t_prev = S, times[i]
        dt = (times[i] - t_prev) / np.timedelta64(1, "s") / (365 * 24 * 3600)
        h_new, p, c = hedge_step(h, -book_delta[i], bool(rebalance[i]), S_prev, S, div_acc, rates[i], dt,
                                 spot_spread[i], costs)
        if rebalance[i] and abs(-book_delta[i] - h) > MIN_TRADE:
            nreb += 1
        h, S_prev, t_prev, div_acc = h_new, S, times[i], 0.0
        h_arr[i], pnl_arr[i], cost_arr[i] = h, p, c
    return h_arr, pnl_arr, cost_arr, nreb
