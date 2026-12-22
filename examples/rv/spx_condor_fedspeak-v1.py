"""SPX 0DTE condor (15 delta, 10:00, held to expiry, MID fills) on days with Fed speakers, next to FOMC, jobs and CPI days.
Speaker dates and start times (New York) are from the Federal Reserve Board calendar and speech list; only events that start between
10:00 and 15:50 on a trading day count (Jul 1 panel started 9:00). Regional Fed presidents and TV interviews are NOT included.
Usage: python spx_condor_fedspeak-v1.py WINGS.parquet   (written by spx_condor_wings-v2.py)"""
import sys

import numpy as np
import pandas as pd

FOMC = "2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29".split()
JOBS = "2025-12-16 2026-01-09 2026-02-11 2026-03-06 2026-05-08 2026-06-05 2026-07-02 2026-08-07".split()
CPI = "2025-12-18 2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12".split()
CHAIR = {"2026-03-30": "Powell, Harvard 10:30", "2026-04-21": "Warsh confirmation hearing 10:00", "2026-07-01": "Warsh, ECB Sintra 9:00",
         "2026-07-14": "Warsh, House testimony 10:00", "2026-07-15": "Warsh, Senate testimony 10:00", "2026-08-28": "Warsh, Jackson Hole 10:00"}
ECON = {"2026-01-14": "Miran", "2026-01-16": "Bowman, Jefferson", "2026-02-06": "Jefferson", "2026-02-09": "Miran", "2026-03-05": "Bowman",
        "2026-04-17": "Waller", "2026-05-22": "Waller", "2026-07-06": "Waller", "2026-07-13": "Waller", "2026-07-15": "Cook"}
OTHER = {"2026-02-11": "Bowman", "2026-02-17": "Barr", "2026-02-18": "Bowman", "2026-02-26": "Bowman", "2026-03-12": "Bowman", "2026-03-31": "Barr",
         "2026-04-14": "Barr", "2026-04-21": "Waller", "2026-05-05": "Bowman, Barr", "2026-05-14": "Bowman", "2026-06-04": "Bowman",
         "2026-06-24": "Cook", "2026-07-14": "Barr, Cook, Bowman"}
D = pd.read_parquet(sys.argv[1]); D = D[D.delta == 0.15].sort_values("day")
D["d"], D["r"], D["pts"] = pd.to_datetime(D.day).dt.strftime("%Y-%m-%d"), D["ret|mid|expiry"], D["pts|mid|expiry"]


def stats(r):
    e = np.r_[1, (1 + r).cumprod()]
    return dict(n=len(r), cagr=100 * (e[-1] ** (252 / len(r)) - 1), sharpe=r.mean() / r.std() * 252 ** .5, vol=100 * r.std() * 252 ** .5,
                maxdd=100 * (e / np.maximum.accumulate(e) - 1).min(), skew=r.skew())


g = D[D.width == 10]; sets = dict(FOMC=FOMC, JOBS=JOBS, CPI=CPI, CHAIR=list(CHAIR), ECON=list(ECON), OTHER=list(OTHER))
assert all(set(v) <= set(g.d) for v in sets.values()), {k: set(v) - set(g.d) for k, v in sets.items()}
base = g
for k, v in sets.items():
    x = g[g.d.isin(v)]
    print(f"{k:6s} days {len(x):2d} full losses {(x.r < -.0099).sum()} losing {(x.r < 0).sum()} mean |move| {x.move.abs().mean():.1f} mean pts {x.pts.mean():.2f} sum {x.pts.sum():.1f}")
print(f"ALL    days {len(g)} full losses {(g.r < -.0099).sum()} losing {(g.r < 0).sum()} mean |move| {g.move.abs().mean():.1f} mean pts {g.pts.mean():.2f}")
print(g[g.d.isin(CHAIR)].assign(who=lambda x: x.d.map(CHAIR))[["d", "who", "move", "pts"]].round(1).to_string(index=False))
print(g[g.d.isin(list(ECON))].assign(who=lambda x: x.d.map(ECON))[["d", "who", "move", "pts"]].round(1).to_string(index=False))
S = {"none": [], "FOMC": FOMC, "jobs": JOBS, "CPI": CPI, "chair": CHAIR, "econ speeches": ECON, "all Fed speakers": [*CHAIR, *ECON, *OTHER],
     "FOMC+chair": [*FOMC, *CHAIR], "FOMC+jobs+chair": [*FOMC, *JOBS, *CHAIR], "FOMC+jobs+CPI+chair": [*FOMC, *JOBS, *CPI, *CHAIR]}
for w in (5, 10, 50):
    h = D[D.width == w]; print("\nwidth", w)
    print(pd.DataFrame([dict(skip=k, **stats(h[~h.d.isin(list(v))].r)) for k, v in S.items()]).round(2).to_string(index=False))
