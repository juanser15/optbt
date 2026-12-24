"""Unfiltered base for the conditions study: four short structures on SPX, 0DTE entered from 10:00 to 15:00 and tenors up to 30 days entered at 14:00, held to expiry.
Mid price, $0.65 a contract, 1% at risk (split over the open trades for longer tenors). Usage: python filter_runs-v1.py HOURLY MARKET OUT"""
import sys
from pathlib import Path

import pandas as pd

from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource
from optbt.structures.spec import StructureSpec

TENOR = {0: (0, 0, 0, 1), 1: (1, 1, 4, 1), 2: (2, 2, 5, 2), 3: (3, 3, 5, 3), 7: (7, 5, 9, 5), 14: (14, 12, 17, 10), 30: (30, 26, 37, 21)}
L = lambda ty, q, d: dict(type=ty, qty=q, by="delta", value=d)
STRUCT = {"condor": [L("P", -1, .15), L("P", 1, .05), L("C", -1, .15), L("C", 1, .05)], "fly": [L("P", -1, .50), L("P", 1, .05), L("C", -1, .50), L("C", 1, .05)],
          "put": [L("P", -1, .15), L("P", 1, .05)], "call": [L("C", -1, .15), L("C", 1, .05)]}


def spec(s, t, k):
    a, lo, hi, n = TENOR[k]
    return StructureSpec.from_dict(dict(root="SPXW", legs=STRUCT[s], dte=dict(target=a, min=lo, max=hi), entry=dict(time=t, max_open=60), size=dict(kind="max_loss", value=1 / n)))


if __name__ == "__main__":
    J = [(s, t, k) for s in STRUCT for t, k in [(f"{h}:00", 0) for h in range(10, 16)] + [("14:00", k) for k in TENOR if k]]
    R = run_many([spec(*j) for j in J], HourSource(sys.argv[1], "SPXW", sys.argv[2], open_reserved=True), "2023-01-01", "2026-12-04")
    o = Path(sys.argv[3]); nm = lambda j: dict(s=j[0], t=j[1], k=j[2])
    pd.concat([r.trades.drop(columns="legs").assign(**nm(j)) for j, r in zip(J, R)], ignore_index=True).to_parquet(o / "trades.parquet")
    pd.concat([r.contrib.assign(**nm(j)) for j, r in zip(J, R)], ignore_index=True).to_parquet(o / "contrib.parquet")
    pd.Series(R[0].daily.index).to_frame("day").to_parquet(o / "days.parquet"); print(len(J), sum(len(r.trades) for r in R), [n for r in R for n in r.notes][:5])
