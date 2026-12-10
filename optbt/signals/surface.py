"""Vol-surface features per clock snapshot (stamped with that snapshot; no data after it is used).

IVs are the vendor's, at the strike whose vendor delta is nearest the target, per (snapshot, expiry) with DTE >= 5,
bid > 0 and IV > 0.01. 30/91-day ATM by total-variance interpolation, 91-day wings linear in vol; flat toward the
short side when only longer expiries exist, NaN when no expiry reaches the target (the 2026-12-10 study's rules).
Realized vol uses the snapshot spot series (log returns between consecutive snapshots of this clock)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS = {"atmP": ("P", -0.5), "atmC": ("C", 0.5), "p10": ("P", -0.10), "p25": ("P", -0.25), "c10": ("C", 0.10)}
MIN_DTE, MIN_IV = 5, 0.01


def interp(T: np.ndarray, v: np.ndarray, T0: float, var: bool = False) -> float:
    """Value at T0 days from (T, v) points sorted by T (NaNs dropped by the caller)."""
    lo, hi = np.flatnonzero(T <= T0), np.flatnonzero(T >= T0)
    if not len(hi):
        return np.nan
    if not len(lo):
        return float(v[hi[0]])
    a, b = lo[-1], hi[0]
    if T[a] == T[b]:
        return float(v[a])
    w = (T0 - T[a]) / (T[b] - T[a])
    if var:
        return float(np.sqrt(((1 - w) * v[a] ** 2 * T[a] + w * v[b] ** 2 * T[b]) / T0))
    return float((1 - w) * v[a] + w * v[b])


def _quotes(store) -> pd.DataFrame:
    ts = store.calendar.values[store._ts_i]
    d = pd.DataFrame({"i": store._ts_i, "e": store._exp_i, "call": store._type, "K": store._strike,
                      "bid": store._bid, "ask": store._ask, "iv": store._iv, "dl": store._delta})
    exp_days = pd.to_datetime(pd.Series(store._exp_codes)).values.astype("datetime64[D]").astype(np.int64)
    day = ts.astype("datetime64[D]").astype(np.int64)
    d["T"] = exp_days[store._exp_i] - day
    return d[(d.bid > 0) & (d.ask >= d.bid) & (d.iv > MIN_IV) & (d.dl != 0) & (d["T"] >= MIN_DTE)]


def surface_features(store, market, rv_window: int = 21) -> pd.DataFrame:
    q = _quotes(store)
    per = {}
    for name, (typ, tgt) in TARGETS.items():
        s = q[q.call == (1 if typ == "C" else 0)].assign(z=lambda x: (x.dl - tgt).abs())
        s = s.sort_values(["i", "e", "z"], kind="stable").drop_duplicates(["i", "e"])  # ties -> lower strike
        per[name] = s.set_index(["i", "e"])[["iv", "T"]]
    S = pd.DataFrame({k: v.iv for k, v in per.items()})
    T = pd.concat([v["T"] for v in per.values()], axis=1).max(axis=1)
    S["T"] = T
    S["atm"] = S[["atmP", "atmC"]].mean(axis=1)
    rows = np.full((len(store.calendar), 5), np.nan)
    for i, g in S.groupby(level=0, sort=True):
        g = g.sort_values("T")
        Tg = g["T"].to_numpy(float)
        for j, (col, T0, var) in enumerate((("atm", 30, True), ("atm", 91, True), ("p10", 91, False),
                                           ("p25", 91, False), ("c10", 91, False))):
            ok = g[col].notna().to_numpy()
            rows[i, j] = interp(Tg[ok], g[col].to_numpy(float)[ok], T0, var) if ok.any() else np.nan
    F = pd.DataFrame(rows, index=store.calendar, columns=["atm1m", "atm3m", "p10", "p25", "c10"])
    spot = market.spot_series.reindex(store.calendar)
    F["rv21"] = np.log(spot).diff().rolling(rv_window).std() * np.sqrt(252)
    F["wing_cost"] = F.p10 - F.rv21
    F["put_skew"] = F.p10 - F.atm3m
    F["call_skew"] = F.c10 - F.atm3m
    F["rel_skew"] = F.p10 / F.atm3m
    F["term"] = F.atm1m / F.atm3m
    return F
