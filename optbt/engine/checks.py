"""Run invariants and look-ahead perturbation helpers."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.result import RunResult


def check_run(result: RunResult, tol: float = 1e-9) -> list[str]:
    """Return a list of violated invariants (empty = clean)."""
    out = []
    d, led = result.daily, result.ledger
    for c in ("opt_cost", "stk_cost"):
        if (d[c] < -tol).any():
            out.append(f"negative {c} on {int((d[c] < -tol).sum())} snapshots")
    if (led.cost < -tol).any():
        out.append(f"negative ledger cost on {int((led.cost < -tol).sum())} trades")
    if led.price.isna().any():
        out.append(f"NaN price in ledger on {int(led.price.isna().sum())} trades")
    if d[["opt_pnl", "opt_cost", "stk_pnl", "stk_cost", "pnl"]].isna().any().any():
        out.append("NaN in daily P&L components")
    if d.ret.isna().any():
        out.append(f"NaN ret on {int(d.ret.isna().sum())} snapshots")
    resid = (d.pnl - (d.opt_pnl - d.opt_cost + d.stk_pnl - d.stk_cost)).abs()
    if (resid > tol).any():
        out.append(f"pnl identity broken on {int((resid > tol).sum())} snapshots (max {resid.max():.3g})")
    if abs(led.cost.sum() - d.opt_cost.sum()) > 1e-6:
        out.append(f"ledger costs {led.cost.sum():.6f} != daily option costs {d.opt_cost.sum():.6f}")
    return out


def _cut(t) -> pd.Timestamp:
    """'after t': a date means from the next calendar day on; a timestamp means strictly later."""
    t = pd.Timestamp(t)
    return t.normalize() + pd.Timedelta(1, "D") if t == t.normalize() else t + pd.Timedelta(1, "ns")


def perturb_after(store: ChainStore, t, seed: int = 0) -> ChainStore:
    """Copy of the store where every quote (bid, ask, vendor IV and greeks) after t is scaled by a random factor in
    [0.5, 2] (one factor per row, seeded). Series caches start empty and nothing is written to disk."""
    s = copy.copy(store)
    cut = np.searchsorted(s.calendar.values, np.datetime64(_cut(t)))
    late = s._ts_i >= cut
    f = np.random.default_rng(seed).uniform(0.5, 2.0, int(late.sum()))
    for c in ("bid", "ask", "iv", "delta", "gamma", "vega", "theta"):
        a = getattr(s, "_" + c).copy()
        a[late] *= f
        setattr(s, "_" + c, a)
    s._series, s.cache_dir, s.cache_root, s.cache_hits = {}, None, None, 0  # never read or write the shared disk cache
    s.__dict__.pop("_unit_cache", None)
    s.data_version = store.data_version + "-perturbed"
    return s


def perturb_market_after(market: MarketData, t, seed: int = 0) -> MarketData:
    m = copy.copy(market)
    late = m.spot_series.index >= _cut(t)
    sp = m.spot_series.copy()
    sp[late] *= np.random.default_rng(seed + 1).uniform(0.5, 2.0, int(late.sum()))
    m.spot_series = sp
    m.data_version = market.data_version + "-perturbed"
    return m


def parity_residuals(store: ChainStore, market: MarketData, ts_list, min_dte: int = 7) -> pd.Series:
    """|C - P - (S - PV(divs) - K e^{-rT})| at the ATM strike of the nearest expiry with >= min_dte days ($/share);
    dividends from the calendar with ex-date before expiry."""
    cache = store.__dict__.setdefault("_parity_qa", {})
    out = {}
    for ts in ts_list:
        ts = pd.Timestamp(ts)
        key = (market.data_version, id(market), ts)
        if key in cache:
            if cache[key] is not None:
                out[ts] = cache[key]
            continue
        cache[key] = None
        day = ts.normalize()
        exps = [e for e in store.expiries(ts) if (pd.Timestamp(e) - day).days >= min_dte]
        S = market.spot_series.get(ts, np.nan)
        if not exps or not np.isfinite(S):
            continue
        e = exps[0]
        c, p = store.quotes(ts, e, "C"), store.quotes(ts, e, "P")
        if c is None or p is None:
            continue
        both = c.join(p, lsuffix="_c", rsuffix="_p", how="inner")
        both = both[(both.bid_c > 0) & (both.bid_p > 0)]
        if both.empty:
            continue
        K = both.index[np.argmin(np.abs(both.index.values - S))]
        row = both.loc[K]
        T = (pd.Timestamp(e) + pd.Timedelta(16, "h") - ts).total_seconds() / (365 * 86400)
        r = market.rate(day)
        dv = market.dividends[(market.dividends.index > day) & (market.dividends.index <= pd.Timestamp(e))]
        pv = float(np.sum(dv.values * np.exp(-r * (dv.index - day).days.values / 365.0)))
        cm, pm = (row.bid_c + row.ask_c) / 2, (row.bid_p + row.ask_p) / 2
        out[ts] = cache[key] = abs(cm - pm - (S - pv - K * np.exp(-r * T)))
    return pd.Series(out, dtype=float)
