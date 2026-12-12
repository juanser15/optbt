"""Sensitivity grid for the SPY overlay: +1 call/put at body delta, gamma-neutral short wings, no delta hedge.
python tools/overlay_grid.py OUT.parquet [shard k of n]"""
import sys, time
import pandas as pd
from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.metrics.core import summarize
from optbt.spec.strategy import Contracts, Hedge, Leg, Monthly, NearestMonthly, Strategy

BODY, WING, TENOR = (0.35, 0.40, 0.45), (0.10, 0.15, 0.20), {"1m": 28, "2m": 56}
EP = {"g2022": ("2022-01-03", "2022-10-12"), "g1516": ("2015-08-17", "2016-02-11"),
      "q418": ("2018-09-20", "2018-12-24"), "c2020": ("2020-02-19", "2020-03-23")}
out, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cells = [(b, w, t) for b in BODY for w in WING for t in TENOR][k::n]
store = ChainStore("store", clock="daily", cache_dir="store/cache")
mk = MarketData("store", clock="daily")
rows, R = [], {}
for b, w, t in cells:
    t0 = time.perf_counter()
    legs = (Leg("C", delta=b, qty=1), Leg("P", delta=-b, qty=1),
            Leg("C", delta=w, qty="gamma_neutral"), Leg("P", delta=-w, qty="gamma_neutral"))
    s = Strategy("SPY", Monthly(), legs, NearestMonthly(min_dte=TENOR[t]), Contracts(1), hedge=Hedge("none"))
    res = run(s, store, mk)
    r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    spy, cash = benchmark(mk, r.index)
    op = res.ledger[res.ledger.reason == "open"]
    ntr = int(len(res.ledger))
    m = summarize(spy + r, cash, spy=spy, trades=ntr)
    row = dict(body=b, wing=w, tenor=t, cagr=m["cagr"], sharpe=m["sharpe"], vol=m["vol"], max_dd=m["max_dd"],
               worst_month=m["worst_month"], beta=m["beta"], trades=ntr, rolls=int(op.ts.nunique()),
               wing_ratio_med=float(-op[op.qty < 0].qty.median()), skipped=res.qa.get("skipped_rolls"),
               violations=len(check_run(res)), secs=round(time.perf_counter() - t0, 1))
    for e, (a, z) in EP.items():
        row[e] = float((1 + r.loc[a:z]).prod() - 1)
    rows.append(row)
    R[f"{int(b*100)}_{int(w*100)}_{t}"] = r
    print(row, flush=True)
pd.DataFrame(rows).to_parquet(out)
pd.DataFrame(R).to_parquet(out.replace(".parquet", "_daily.parquet"))
