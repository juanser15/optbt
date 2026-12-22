"""SPX 0DTE condor (15 delta, 10:00, held to expiry, MID fills): results on scheduled event days and with those days skipped.
Dates: FOMC decision days from federalreserve.gov, jobs and CPI days from the BLS release calendar.
Usage: python spx_condor_events-v1.py WINGS.parquet   (written by spx_condor_wings-v2.py)"""
import sys

import numpy as np
import pandas as pd

FOMC = "2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29".split()
JOBS = "2025-12-16 2026-01-09 2026-02-11 2026-03-06 2026-05-08 2026-06-05 2026-07-02 2026-08-07".split()   # Apr 3 = Good Friday
CPI = "2025-12-18 2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12".split()
D = pd.read_parquet(sys.argv[1]); D = D[D.delta == 0.15].sort_values("day")
D["d"], D["r"], D["pts"] = pd.to_datetime(D.day).dt.strftime("%Y-%m-%d"), D["ret|mid|expiry"], D["pts|mid|expiry"]


def stats(r):
    e = np.r_[1, (1 + r).cumprod()]
    return dict(n=len(r), cagr=100 * (e[-1] ** (252 / len(r)) - 1), sharpe=r.mean() / r.std() * 252 ** .5, vol=100 * r.std() * 252 ** .5,
                maxdd=100 * (e / np.maximum.accumulate(e) - 1).min(), skew=r.skew())


g = D[D.width == 10]
for k, v in dict(FOMC=FOMC, JOBS=JOBS, CPI=CPI).items():
    x = g[g.d.isin(v)]; print(k, "days traded", len(x), "of", len(v), "full losses", (x.r < -.0099).sum(), "sum pts %.1f" % x.pts.sum())
    print(x[["d", "move", "pts"]].round(1).to_string(index=False, header=False))
x = g[~g.d.isin(FOMC + JOBS + CPI)]; print("other days", len(x), "full losses", (x.r < -.0099).sum(), "sum pts %.1f" % x.pts.sum())
o = []
for w, h in D.groupby("width"):
    for k, v in {"none": [], "FOMC": FOMC, "FOMC+jobs": FOMC + JOBS, "FOMC+jobs+CPI": FOMC + JOBS + CPI}.items():
        o.append(dict(width=w, skip=k, **stats(h[~h.d.isin(v)].r)))
print(pd.DataFrame(o).round(2).to_string(index=False))
