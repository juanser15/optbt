"""0DTE iron condors on the open minute sessions: sell the call and put at the target delta at 10:00 New York, buy wings 0.5% of
spot further out, close at 15:50. Notional = NAV. Usage: python examples/rv/zdte_condor_grid-v1.py MINUTE_DIR MARKET_DIR OUT.csv"""
import sys
import warnings

import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.intraday.engine import Exec, run_intraday
from optbt.intraday.strategies import make

warnings.filterwarnings("ignore")
st, rows, curves = MinuteStore(sys.argv[1], sys.argv[2]), [], {}
for root, nav in (("SPY", 1e6), ("SPXW", 1e7)):       # SPXW needs a larger account for whole contracts at 1x notional
    for d in (0.10, 0.20, 0.30):
        for stop in (0.0, 2.0):
            r = run_intraday(make("zdte_short", dict(root=root, delta=d, wings=0.5, stop=stop)), st, nav0=nav, ex=Exec())
            s, D = r.summary, r.daily
            rows.append(dict(root=root, delta=d, stop=stop, cagr=s["cagr"], sharpe=s["sharpe"], vol=s["vol"], max_dd=s["max_dd"],
                             trades=s["trades"], days=s["sessions_traded"], win=(D.ret[D.trades > 0] > 0).mean(), worst=D.ret.min(),
                             gross=(s["pnl_options"] + s["pnl_hedge"]) / nav, costs=s["total_costs"] / nav))
            curves[f"{root} {int(100 * d)}d stop{stop:g}"] = (1 + D.ret).cumprod()
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[3], index=False)
pd.DataFrame(curves).to_parquet(sys.argv[3].replace(".csv", ".parquet"))
