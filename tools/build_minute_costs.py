"""Median relative half-spreads near the close by root, tenor and |delta| bucket, from the minute quotes.

    python tools/build_minute_costs.py MINUTE_DIR MARKET_DIR OUT.parquet [--every 5] [--end 2026-09-03]

Quotes standing at 15:55 ET; half-spread / mid; buckets body |delta| >= 0.35, shoulder 0.15-0.35, wing 0.03-0.15 on OTM
options (the ITM side is worse in $ but is traded through its OTM partner); tenors in calendar days 1-10, 11-24, 25-45."""
import argparse

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.intraday.engine import MinuteContext

ap = argparse.ArgumentParser()
ap.add_argument("minute"); ap.add_argument("market"); ap.add_argument("out")
ap.add_argument("--every", type=int, default=5); ap.add_argument("--end", default="2026-09-03")
a = ap.parse_args()
st, rows = MinuteStore(a.minute, a.market), []
for r in st.roots():
    for d in [x for x in st.days(r) if x <= pd.Timestamp(a.end)][:: a.every]:
        s = st.session(r, d, 45)
        ctx = MinuteContext(s, s.end - 5, 1e6, {}, {}, {})
        for dte in sorted(s.F):
            if dte < 1:
                continue
            c = ctx.chain(dte)
            F = ctx.forward(dte)
            c = c[(c.age <= 5) & c.delta.notna() & np.where(c["type"] == "C", c.strike >= F, c.strike < F)]
            if len(c):
                rows.append(pd.DataFrame(dict(root=r, dte=dte, ad=c.delta.abs(), hs=(c.ask - c.bid) / 2 / c.mid)))
q = pd.concat(rows)
q["tenor"] = pd.cut(q.dte, [0, 10, 24, 45], labels=[10, 24, 45]).astype(int)
q["bucket"] = pd.cut(q.ad, [0.03, 0.15, 0.35, 1.0], labels=["wing", "shoulder", "body"], right=False).astype(object)
t = q.dropna().groupby(["root", "tenor", "bucket"]).hs.median().unstack().reset_index()
t.to_parquet(a.out, index=False)
print(t.round(4).to_string())
