"""P&L of each option leg, split by Greek, from the ledger and the store's marks. Sums exactly to the run's opt_pnl:
delta + gamma + vega + vanna + volga + theta + residual = actual, per leg and per snapshot (metrics.attribution)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.metrics.attribution import BUCKETS, waterfall
from optbt.pricing.bs import implied_vol

YEAR = 365 * 86400.0


def leg_labels(ledger: pd.DataFrame) -> dict:
    """(expiry, type, strike) -> 'short C', or 'short C 1', 'short C 2' (by strike) when a roll opens several alike."""
    out = {}
    for _, g in ledger[ledger.reason.isin(["open", "restrike"])].groupby("ts"):
        g = g.assign(side=np.where(g.qty < 0, "short", "long"))
        for (side, ty), x in g.groupby(["side", "type"]):
            ks = sorted(x.strike.unique())
            for r in x.itertuples():
                lab = f"{side} {ty}" + (f" {ks.index(r.strike) + 1}" if len(ks) > 1 else "")
                out.setdefault((str(r.expiry)[:10], r.type, float(r.strike)), lab)
    return out


def leg_attribution(res, store, market) -> pd.DataFrame:
    """Long frame: ts, leg, actual, the six buckets, residual ($, before costs, per the run's own contract sizes)."""
    L = res.ledger
    cal, first = store.calendar, store.ts_index(res.daily.index[0])
    lab = leg_labels(L)
    parts = []
    for (e, ty, K), g in L.groupby(["expiry", "type", "strike"]):
        key = (str(e)[:10], ty, float(K))
        s = store.series(*key)
        tr = g.sort_values("ts", kind="stable")
        i_tr = np.array([store.ts_index(t) for t in tr.ts])
        lo, hi = i_tr.min(), i_tr.max()
        if abs(tr.qty.sum()) > 1e-9:
            hi = store.ts_index(res.daily.index[-1])
        ix = np.arange(lo, hi + 1)
        k = ix - int(s.idx[0])
        mid = np.full(len(ix), np.nan)
        ok = (k >= 0) & (k < len(s.idx))
        mid[ok] = s.mid[k[ok]]
        q = np.zeros(len(ix))
        np.add.at(q, i_tr - lo, tr.qty.to_numpy(float))
        q = np.cumsum(q)                      # contracts held after each snapshot's trades
        end = tr[tr.reason.isin(["expiry", "exercise"])]
        exp_at = {store.ts_index(t) - lo: p for t, p in zip(end.ts, end.price)}
        m1 = mid.copy()
        for j, p in exp_at.items():
            m1[j] = p
        S = np.array([market.spot(cal[i]) for i in ix], float)
        T = np.maximum(((pd.Timestamp(key[0]) + pd.Timedelta(16, "h")) - cal[ix]).total_seconds().to_numpy() / YEAR, 0.0)
        r = float(market.rate(cal[lo])); y = float(market.qyield(cal[lo]))
        iv = implied_vol(mid, S, K, np.maximum(T, 1e-6), r, y, ty)
        iv = pd.Series(np.atleast_1d(iv)).where(lambda v: v > 0.005).ffill().bfill().fillna(0.3).to_numpy()
        a, b = slice(None, -1), slice(1, None)
        act = m1[b] - mid[a]
        T1, s1 = T[b].copy(), iv[b].copy()
        for j in exp_at:
            if j > 0:
                T1[j - 1] = 0.0 if T[j] * YEAR < 5 * 86400 else T1[j - 1]
                s1[j - 1] = iv[j - 1]
        w = waterfall(S[a], S[b], iv[a], s1, K, np.maximum(T[a], 1e-6), T1, r, y, ty)
        f = pd.DataFrame({n: w[n] * q[a] * 100.0 for n in BUCKETS})
        f["actual"] = act * q[a] * 100.0
        f["ts"], f["leg"] = cal[ix[b]], lab.get(key, "other")
        parts.append(f[np.abs(q[a]) > 1e-9])
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*BUCKETS, "actual", "ts", "leg"])
    d["residual"] = d.actual - d[list(BUCKETS)].sum(axis=1)
    return d.groupby(["ts", "leg"], as_index=False)[["actual", *BUCKETS, "residual"]].sum()
