"""Stock delta hedge. Shares signed (+ long), spot in $/share, r continuous annual, dt in years of 365 days."""
from __future__ import annotations

import numba
import numpy as np

from optbt.engine.costs import stock_cost
from optbt.spec.strategy import Costs

MIN_TRADE = 1e-9  # shares: smaller changes are not traded


def hedge_step(h_prev: float, target: float, rebalance: bool, S_prev: float, S: float, div: float, r: float,
               dt: float, spot_spread: float, costs: Costs) -> tuple[float, float, float]:
    """Carry h_prev over (prev, now]: price move, dividends (+h*div: received long, paid short), financing at r
    (long pays, short earns). Then, if rebalance, trade to target. Returns (h, stk_pnl, stk_cost)."""
    pnl = h_prev * (S - S_prev) + h_prev * div - h_prev * S_prev * r * dt
    if not rebalance:
        return h_prev, pnl, 0.0
    chg = abs(target - h_prev)
    return target, pnl, (stock_cost(target - h_prev, spot_spread, costs) if chg > MIN_TRADE else 0.0)


@numba.njit(cache=True)
def _hedge_kernel(book_delta, spot, spot_spread, t_sec, rates, divs, rebalance, half, per_share, i0, i1):
    n = spot.shape[0]
    h_arr, pnl_arr, cost_arr = np.zeros(n), np.zeros(n), np.zeros(n)
    h, S_prev, t_prev, nreb, div_acc, started = 0.0, np.nan, 0, 0, 0.0, False
    for i in range(i0, i1 + 1):
        div_acc += divs[i]
        S = spot[i]
        if not np.isfinite(S):
            h_arr[i] = h
            continue
        if not started:
            S_prev, t_prev, started = S, t_sec[i], True
        dt = (t_sec[i] - t_prev) / (365 * 24 * 3600)
        pnl = h * (S - S_prev) + h * div_acc - h * S_prev * rates[i] * dt
        c = 0.0
        if rebalance[i]:
            target = -book_delta[i]
            chg = abs(target - h)
            if chg > MIN_TRADE:
                c = chg * ((spot_spread[i] / 2.0 if half else 0.0) + per_share)
                nreb += 1
            h = target
        S_prev, t_prev, div_acc = S, t_sec[i], 0.0
        h_arr[i], pnl_arr[i], cost_arr[i] = h, pnl, c
    return h_arr, pnl_arr, cost_arr, nreb


def run_hedge(book_delta: np.ndarray, spot: np.ndarray, spot_spread: np.ndarray, times: np.ndarray, rates: np.ndarray,
              divs: np.ndarray, rebalance: np.ndarray, costs: Costs, i0: int, i1: int):
    """Hedge pass over calendar positions [i0, i1] (numba kernel, same arithmetic as hedge_step). Snapshots without
    a spot are skipped (h carried across). book_delta in shares; returns (h, stk_pnl, stk_cost, n_rebalances)."""
    t_sec = np.asarray(times).astype("datetime64[s]").astype(np.int64)
    return _hedge_kernel(np.asarray(book_delta, np.float64), np.asarray(spot, np.float64),
                         np.asarray(spot_spread, np.float64), t_sec, np.asarray(rates, np.float64),
                         np.asarray(divs, np.float64), np.asarray(rebalance, np.bool_), bool(costs.stock_half_spread),
                         float(costs.stock_per_share), int(i0), int(i1))
