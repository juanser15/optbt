"""Conditions as filters: state means with circular-shift p-values, then walk-forward. See docs/conditions-2026-12-24.md. Usage: python filter_study-v1.py HOURLY MARKET COND.parquet SPX_OPEN.csv RUNS_DIR"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.structures.sources import HourSource

hr, mk, cf, of, o = sys.argv[1:6]; o = Path(o)
T = pd.read_parquet(o / "trades.parquet"); T["r"] = 100 * T.points / T.max_loss; D = pd.DatetimeIndex(pd.read_parquet(o / "days.parquet").day)
C = pd.read_parquet(cf).ffill(limit=3); C = C.iloc[C.index.searchsorted(D) - 1].set_axis(D)                      # last close strictly before the session
H = range(10, 16); f = o / "atm.parquet"
if not f.exists():
    s = HourSource(hr, "SPXW", mk, open_reserved=True); R = {}
    for d in s.days():
        if d < pd.Timestamp("2022-06-01") or d > D[-1]: continue
        try: v = s.view(d, [d])
        except KeyError: continue
        x = dict(C=v.settle)
        for h in H:
            j = np.flatnonzero(v.m == h * 60 - 570)
            if len(j) and (h * 60 - 570) < v.end:
                F = v.forward(d)[j[0]]
                if np.isfinite(F): x[f"F{h}"] = F; x[f"S{h}"] = float(v._px(d, np.array(["C", "P"]), np.array([F, F]), j[0])[0].sum())
        R[d] = x
    pd.DataFrame(R).T.to_parquet(f)
A = pd.read_parquet(f); op = pd.read_csv(of, parse_dates=["date"]).set_index("date"); vix = op.vix_close.shift(); opn = op.spx_open.reindex(A.index)
rk = lambda x: x.dropna().rolling(253, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean(), raw=True).reindex(x.index)
P, M, MV = {}, {}, {}
for h in H:
    mv = (A.C - A[f"F{h}"]).abs() / A[f"F{h}"]; P[h] = rk(A[f"S{h}"] / A[f"F{h}"] / mv.rolling(20, min_periods=15).mean().shift())
    MV[h] = A[f"F{h}"] / opn - 1; M[h] = rk(MV[h].abs() / (vix.reindex(A.index) / 100 / 252 ** .5))
th = lambda x: pd.Series(np.where(x.isna(), np.nan, np.where(x < 1 / 3, 0, np.where(x < 2 / 3, 1, 2))), x.index)
PCT = ["gex", "slope", "skew", "level", "rich", "letf", "dix", "illiq"]
ST = pd.DataFrame({c: th(C[c]) for c in PCT} | {"hmm": C.hmm, "vc": C.vc + 1, "cta": C.cta + 1, "pens": C.pens})
JOBS = [(s, t, k) for s in ("condor", "fly", "put", "call") for t, k in [(f"{h}:00", 0) for h in H] + [("14:00", k) for k in (1, 2, 3, 7, 14, 30)]]


def states(j):
    h = int(j[1][:2]); S = ST.copy(); S["move"] = th(M[h].reindex(D))
    if j[2] == 0: S["price"] = th(P[h].reindex(D))
    return S


def corr(a, b):                                                       # circular cross-correlation: sum_i a[i] b[i - s] for every shift s
    return np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), len(a))


G = {j: x.set_index("entry") for j, x in T.groupby(["s", "t", "k"])}
if __name__ == "__main__":
    out, null = [], []
    for j in JOBS:
        r = G[j].r.reindex(D); ok = r.notna().to_numpy(); y = np.where(ok, r, 0.0); S = states(j)
        for c in S:
            v = S[c]
            for z in sorted(v.dropna().unique()):
                m = (v == z).to_numpy(float); n = corr(ok.astype(float), m); a = corr(y, m); N, Y = ok.sum(), y.sum()
                if n[0] < 20: continue
                with np.errstate(all="ignore"): d = a / n - (Y - a) / (N - n)
                q = np.nan_to_num(d[21:-20]); out.append(dict(s=j[0], t=j[1], k=j[2], c=c, z=int(z), n=int(round(n[0])), r=a[0] / n[0], rest=(Y - a[0]) / (N - n[0]), d=d[0], z_=d[0] / q.std(), p=(1 + (np.abs(q) >= abs(d[0])).sum()) / (1 + len(q))))
                null.append(q / q.std())
    X = pd.DataFrame(out); X["pmax"] = [(np.max(np.abs(np.array(null)), 0) >= abs(v)).mean() for v in X.z_]
    i = X.p.sort_values().index; X["q"] = (X.p[i] * len(X) / np.arange(1, len(X) + 1))[::-1].cummin()[::-1]
    X.to_parquet(o / "cells.parquet"); print(len(X), "pruebas; p<5%", (X.p < .05).mean().round(3), "q<10%", (X.q < .1).sum(), "pmax<10%", (X.pmax < .1).sum())
    print(X.sort_values("p").head(30).round(3).to_string())
    for j in (("condor", "14:00", 0), ("fly", "14:00", 0), ("condor", "14:00", 1), ("condor", "14:00", 2), ("condor", "14:00", 7), ("fly", "14:00", 2), ("condor", "14:00", 30)):
        q = X[(X.s == j[0]) & (X.t == j[1]) & (X.k == j[2])]; print(j); print(q.pivot(index="c", columns="z", values="r").round(1).join(q.pivot(index="c", columns="z", values="n").add_prefix("n")).join(q.groupby("c").p.min()).to_string())
