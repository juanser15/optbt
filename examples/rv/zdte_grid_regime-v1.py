"""SPX same-day structures: delta x wing x entry time, then event-day and regime filters.

2012-06 to 2023-08 (hourly real bid/ask) is used to choose. Two later periods only check: 2023-08-15 to 2025-12-08 (hourly trades, fitted prices, entry on the next
full hour) and 2025-12-09 to 2026-09-03 (1-minute real bid/ask).
Every trade risks 1% of the account at mid, $0.65 a contract, held to the close. One trade a day at a fixed % risk, so a filter is exactly the same as dropping
the other days (checked against the engine). Regime known at the previous close. Usage: python zdte_grid_regime-v1.py CBOE MINUTE MARKET HOURLY OUTDIR"""
import itertools
import sys
from pathlib import Path

import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource, MinuteSource, QuoteHourSource
from optbt.structures.spec import StructureSpec

DELTA, WING, TIME = (.05, .10, .15, .20, .30), (.25, .5, 1., 2.), ("10:30", "11:30", "12:30", "13:30")
KINDS = ("condor", "put spread", "call spread")


def spec(kind="condor", d=.15, w=.5, t="10:30", **kw):
    P = [dict(type="P", qty=-1, by="delta", value=d), dict(type="P", qty=1, by="offset_pct", value=-w)]
    C = [dict(type="C", qty=-1, by="delta", value=d), dict(type="C", qty=1, by="offset_pct", value=w)]
    legs = dict(condor=P + C, **{"put spread": P, "call spread": C}).get(kind) or [dict(type="P", qty=1, by="points", value=0), dict(type="C", qty=1, by="points", value=0)]
    legs = [dict(l, ref=i) if l["by"].startswith("offset") else l for i, l in enumerate(legs)]
    return StructureSpec.from_dict(dict(dict(root="SPXW", legs=legs, entry=dict(time=t), size=dict(kind="max_loss", value=1)), **kw))


if __name__ == "__main__":
    cb, mn, mk, hr, out = sys.argv[1:6]
    out = Path(out)
    S = dict(long=QuoteHourSource(cb, "SPXW", mk), recent=MinuteSource(MinuteStore(mn, mk), "SPXW"), gap=HourSource(hr, "SPXW", mk))
    J = {("condor", d, w, t): spec("condor", d, w, t) for d, w, t in itertools.product(DELTA, WING, TIME)}
    J.update({(k, d, .5, t): spec(k, d, .5, t) for k in KINDS[1:] for d in DELTA for t in TIME})
    J.update({("long straddle", 0, 0, t): spec("long straddle", t=t) for t in TIME})
    for nm, s in S.items():
        res = run_many(list(J.values()), s, *(("2023-08-15", "2025-12-08") if nm == "gap" else ()), progress=lambda i, n: print(nm, i, n, flush=True) if i % 400 == 0 else None)
        T = pd.concat([r.trades.assign(kind=k[0], delta=k[1], wing=k[2], time=k[3]) for k, r in zip(J, res)], ignore_index=True)
        T.to_parquet(out / f"trades_{nm}.parquet")
        res[0].daily.index.to_series().to_frame("day").to_parquet(out / f"days_{nm}.parquet")
        print(nm, len(T), T.groupby("kind").size().to_dict())
    X = {("condor", ex): spec("condor", .15, .5, "10:30", exit=e) for ex, e in {"hold": {}, "TP 50%": dict(take_profit=.5), "SL 2x": dict(stop_loss=2), "SL 3x": dict(stop_loss=3), "touch": dict(touch=True), "TP 50% + SL 2x": dict(take_profit=.5, stop_loss=2)}.items()}
    pd.concat([r.trades.assign(rule=k[1]) for k, r in zip(X, run_many(list(X.values()), S["recent"]))]).to_parquet(out / "exits_recent.parquet")
