"""Cboe hourly option snapshots (bid/ask, OHLC, Greeks) -> compact read-only store of real quotes for the structure engine.

In:  a folder with the raw parquet files (columns quote_datetime, trade_date, root, expiration, strike, option_type, bid, ask, active_underlying_price).
Out: OUT/<ROOT>/YYYY-MM.parquet   one row per day and contract: day, expiry, type, strike, b0.., a0.. = bid and ask in cents at each grid point, -1 = no row
     OUT/<ROOT>_fwd.parquet       day, end, expiry, F0.. forward from put-call parity (median of the 5 strikes with the closest call and put)
Grid: 10:30 .. 15:30 and the 16:15 close (stored as minute 390); on half days 10:30, 11:30, 12:30 and 13:15 (minute 210).
Expiry = the day the contract settles: SPX dated on a Saturday (before 2015) or a holiday is moved back to the previous session.
Usage: python build_cboe_hours.py RAW_DIR OUT_DIR ROOT[,ROOT] [MAX_DTE=95]"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

raw, out, roots = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
MAXD = int(sys.argv[4]) if len(sys.argv) > 4 else 95
FULL = {"10:30": 0, "11:30": 1, "12:30": 2, "13:30": 3, "14:30": 4, "15:30": 5, "16:15": 6}
HALF = {"10:30": 0, "11:30": 1, "12:30": 2, "13:15": 3}
con = duckdb.connect()
con.execute("set memory_limit='3GB'")
con.execute("set threads=2")
con.execute(f"create view q as select * from read_parquet('{raw}/*.parquet', union_by_name=true)")
days = pd.DatetimeIndex(con.execute("select distinct trade_date from q order by 1").df().trade_date)


def settle_day(e):
    """last session on or before the printed expiration (weekends and holidays move back); beyond the data: skip weekends only"""
    if e > days[-1]:
        return e - pd.Timedelta(max(0, e.weekday() - 4), "D")
    return days[days.searchsorted(e, side="right") - 1]


def forwards(p, n):
    """rows (day, expiry, F0..): parity on two-sided quotes only"""
    c, q = p[p["type"] == "C"], p[p["type"] == "P"]
    x = c.merge(q, on=["day", "expiry", "strike"], suffixes=("c", "p"), validate="one_to_one")
    r = []
    for j in range(n):
        ok = (x[f"b{j}c"] > 0) & (x[f"b{j}p"] > 0) & (x[f"a{j}c"] >= x[f"b{j}c"]) & (x[f"a{j}p"] >= x[f"b{j}p"])
        y = x[ok]
        d = (y[f"b{j}c"] + y[f"a{j}c"] - y[f"b{j}p"] - y[f"a{j}p"]) / 200.0
        y = pd.DataFrame(dict(day=y.day, expiry=y.expiry, F=d + y.strike, d=d.abs())).sort_values("d")
        r.append(y.groupby(["day", "expiry"]).head(5).groupby(["day", "expiry"]).F.median().rename(f"F{j}"))
    return pd.concat(r, axis=1).reset_index()


for root in roots:
    (out / root).mkdir(parents=True, exist_ok=True)
    fw = []
    for per in days.to_period("M").unique():
        a, b = per.start_time.date(), per.end_time.date()
        x = con.execute(f"""select trade_date as day, expiration as expiry, option_type as type, cast(strike as double) as strike, strftime(quote_datetime,'%H:%M') as t,
            cast(round(bid*100) as integer) as b, cast(round(ask*100) as integer) as a from q where root='{root}' and trade_date between '{a}' and '{b}'
            and date_diff('day', trade_date, expiration) <= {MAXD} and strike between 0.55*active_underlying_price and 1.35*active_underlying_price""").df()
        if x.empty:
            continue
        x["day"], x["expiry"] = pd.to_datetime(x.day), pd.to_datetime(x.expiry)
        m = {e: settle_day(e) for e in x.expiry.unique()}
        x["expiry"] = x.expiry.map(m)
        half = x.groupby("day").t.agg(lambda v: "13:15" in set(v))
        h = x.day.map(half).to_numpy()
        x["j"] = np.where(h, x.t.map(HALF), x.t.map(FULL))
        x = x.dropna(subset=["j"]).drop_duplicates(["day", "expiry", "type", "strike", "j"])
        w = x.pivot(index=["day", "expiry", "type", "strike"], columns="j", values=["b", "a"])
        w.columns = [f"{c}{int(j)}" for c, j in w.columns]
        cols = [f"{c}{j}" for c in "ba" for j in range(7)]
        w = w.reindex(columns=cols).fillna(-1).astype("int32").reset_index()
        w["strike"] = w.strike.astype("float32")
        f = forwards(w, 7)
        f.insert(1, "end", np.where(f.day.map(half), 210, 390))
        fw.append(f)
        w.to_parquet(out / root / f"{per}.parquet", index=False, compression="zstd", row_group_size=60000)
        print(root, per, len(w), w.day.nunique(), flush=True)
    pd.concat(fw, ignore_index=True).to_parquet(out / f"{root}_fwd.parquet", index=False)
