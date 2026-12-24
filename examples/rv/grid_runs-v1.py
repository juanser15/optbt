"""Parameter grids for the condor: short x long delta at 0DTE, 2 and 14 days; tenors; entry hour; early exits. Unfiltered, at mid. Usage: python grid_runs-v1.py HOURLY MARKET OUT PART(0|1)"""
import sys
from pathlib import Path

import pandas as pd

from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource
from optbt.structures.spec import StructureSpec

TEN = {0: (0, 0, 0, 1), 2: (2, 2, 5, 2), 5: (5, 4, 6, 3), 7: (7, 5, 9, 5), 10: (10, 8, 12, 7), 14: (14, 12, 17, 10), 21: (21, 18, 25, 15)}


def spec(k, s=.15, w=.05, t="14:00", ex=None):
    a, lo, hi, n = TEN[k]; L = [dict(type=y, qty=q, by="delta", value=v) for y in "PC" for q, v in ((-1, s), (1, w))]
    return StructureSpec.from_dict(dict(root="SPXW", legs=L, dte=dict(target=a, min=lo, max=hi), entry=dict(time=t, max_open=60), size=dict(kind="max_loss", value=1 / n), exit=ex or {}))


J = {}
for k in (0, 2, 14):
    for s in (.10, .15, .20, .25, .30):
        for w in (.02, .05, .08): J[("delta", k, f"{s:.2f}", f"{w:.2f}")] = spec(k, s, w)
for k in (5, 7, 10, 21): J[("tenor", k, "", "")] = spec(k)
for k in (2, 14):
    for t in ("10:00", "11:00", "12:00", "13:00", "15:00"): J[("hour", k, t, "")] = spec(k, t=t)
for n, ex in (("take 50%", dict(mode="expiry", take_profit=.5)), ("take 75%", dict(mode="expiry", take_profit=.75)), ("close at 7 days", dict(mode="time", time="14:00", dte=7)), ("stop 2x", dict(mode="expiry", stop_loss=2.0))): J[("exit", 14, n, "")] = spec(14, ex=ex)

if __name__ == "__main__":
    p = int(sys.argv[4]); K = list(J)[p::2]; R = run_many([J[k] for k in K], HourSource(sys.argv[1], "SPXW", sys.argv[2], open_reserved=True), "2023-01-01", "2026-12-04"); o = Path(sys.argv[3]); nm = lambda k: dict(g=k[0], k=k[1], a=k[2], b=k[3])
    pd.concat([r.trades.drop(columns="legs").assign(**nm(k)) for k, r in zip(K, R)], ignore_index=True).to_parquet(o / f"gt{p}.parquet"); pd.concat([r.contrib.assign(**nm(k)) for k, r in zip(K, R)], ignore_index=True).to_parquet(o / f"gc{p}.parquet"); print(len(K), sum(len(r.trades) for r in R), "done")
