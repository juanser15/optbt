"""Median half-spread of the 1-minute quotes by days to expiry and option mid -> half_spread_<ROOT>.json (points).
Usage: python build_half_spreads.py MINUTE_DIR ROOT MARKET_DIR OUT.json [every_nth_day=6]"""
import json
import sys

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore

st, root = MinuteStore(sys.argv[1], sys.argv[3]), sys.argv[2]
DTE, MID = [0, 1, 3, 6, 10, 20, 32], [0.1, 0.5, 1, 2, 3, 5, 10, 20, 40, 80]
L = []
for d in st.days(root)[:: int(sys.argv[5]) if len(sys.argv) > 5 else 6]:
    s = st.session(root, d, 45)
    for m in (30, 90, 210, 330, 380):
        if m >= s.end:
            continue
        b, a = s.bid[:, m], s.ask[:, m]
        ok = (b > 0) & (a > b) & (s.age[:, m] <= 5)
        L.append(pd.DataFrame(dict(dte=s.contracts.dte.to_numpy()[ok], mid=((a + b) / 2)[ok], h=((a - b) / 2)[ok])))
x = pd.concat(L)
x["d"] = np.searchsorted(DTE, x.dte, side="right") - 1
x["k"] = np.abs(np.log(x.mid.to_numpy()[:, None] / np.array(MID))).argmin(1)
t = x.groupby(["d", "k"]).h.median().unstack().reindex(index=range(len(DTE)), columns=range(len(MID))).interpolate(axis=1, limit_direction="both").ffill().bfill()
json.dump(dict(dte=DTE, mid=MID, half=t.round(4).to_numpy().tolist(), days=len(L) // 5, quotes=len(x), note="2025-12 to 2026-09 quotes; earlier years are assumed to have the same spreads"), open(sys.argv[4], "w"))
print(t.set_axis(DTE).set_axis(MID, axis=1).round(3).to_string())
