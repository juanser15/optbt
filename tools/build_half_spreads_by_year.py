"""Median half-spread by YEAR, days to expiry and option mid, from the Cboe hourly quotes; added as `years` to half_spread_<ROOT>.json.
Only quotes with a bid count, 10:30 to 15:30. Usage: python build_half_spreads_by_year.py CBOE_STORE ROOT half_spread_ROOT.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

store, root, js = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
T = json.loads(js.read_text())
D, M = T["dte"], np.array(T["mid"], float)
Y = {}
for f in sorted((store / root).glob("*.parquet")):
    x = pd.read_parquet(f)
    dte = (x.expiry - x.day).dt.days.to_numpy()
    for j in (0, 2, 5):
        b, a = x[f"b{j}"].to_numpy() / 100, x[f"a{j}"].to_numpy() / 100
        ok = (b > 0) & (a > b) & (dte <= 45)
        mid = (a[ok] + b[ok]) / 2
        Y.setdefault(f.stem[:4], []).append(pd.DataFrame(dict(d=np.searchsorted(D, dte[ok], side="right") - 1, k=np.abs(np.log(mid[:, None] / M)).argmin(1), h=((a - b)[ok] / 2).astype("float32"))))
T["years"] = {}
for y, L in Y.items():
    t = pd.concat(L).groupby(["d", "k"]).h.median().unstack().reindex(index=range(len(D)), columns=range(len(M)))
    t = t.interpolate(axis=1, limit_direction="both").ffill().bfill()
    T["years"][y] = t.round(4).to_numpy().tolist()
T["note"] = "years: Cboe hourly quotes of that year (2012 to August 2023). Other years: Databento 1-minute quotes, 2025-12 to 2026-09"
js.write_text(json.dumps(T))
i, k = [D.index(v) for v in (0, 6)], [T["mid"].index(v) for v in (0.5, 2, 5, 20)]
print("half-spread at mid 0.5 / 2 / 5 / 20: same day | about a week")
for y, h in list(T["years"].items()) + [("2026", T["half"])]:
    print(y, " | ".join("  ".join(f"{h[a][b]:.3f}" for b in k) for a in i))
