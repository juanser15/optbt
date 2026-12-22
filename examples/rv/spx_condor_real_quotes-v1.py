"""SPX iron condors on real hourly bid/ask (Cboe, June 2012 to August 2023): weekly, same day and monthly (morning settlement).
Same trades priced from the hourly-trade fit as a check of that data set.
Usage: python spx_condor_real_quotes-v1.py CBOE_STORE HOURLY_STORE MARKET_DIR"""
import sys

import pandas as pd

from optbt.structures.engine import run_structure, stats, trade_stats
from optbt.structures.sources import HourSource, QuoteHourSource
from optbt.structures.spec import StructureSpec

cb, hr, mk = sys.argv[1:4]
Q = {r: QuoteHourSource(cb, r, mk) for r in ("SPXW", "SPX")}
H = HourSource(hr, "SPXW", mk)


def spec(root, dte, days, frac, wing=0.5, d=.15, t="10:30", ex=None):
    return StructureSpec.from_dict(dict(root=root, legs=[dict(type="P", qty=-1, by="delta", value=d), dict(type="P", qty=1, by="offset_pct", ref=1, value=-wing),
        dict(type="C", qty=-1, by="delta", value=d), dict(type="C", qty=1, by="offset_pct", ref=3, value=wing)], dte=dict(target=dte[0], min=dte[1], max=dte[2]),
        entry=dict(time=t, weekdays=days), exit=ex or {}, fills=dict(spread_frac=frac, commission=.65), size=dict(kind="max_loss", value=1)))


def line(name, r):
    s, t = stats(r.daily.ret), trade_stats(r.trades)
    print(f"{name:46s} n {t['trades']:5d}  CAGR {s['cagr']:7.2%}  Sharpe {s['sharpe']:5.2f}  vol {s['vol']:6.2%}  maxDD {s['max_dd']:7.2%}  skew {s['skew']:5.2f}  win {t['win']:.0%}  prem {t['avg_premium']:5.2f}  pts {t['avg_points']:6.2f}", flush=True)


W, Z, M = (7, 5, 9), (0, 0, 0), (30, 24, 38)
A = {}
for nm, dte, days in (("weekly", W, [4]), ("0DTE", Z, None)):
    for f in (0, 1):
        r = A[nm, f] = run_structure(spec("SPXW", dte, days, f), Q["SPXW"])
        line(f"{nm}, quotes, {'mid' if not f else 'crossing the spread'}", r)
r = {}
for f in (0, 1):
    line(f"monthly SPX (AM), one at a time, {'mid' if not f else 'cross'}", run_structure(spec("SPX", M, None, f), Q["SPX"]))
    line(f"monthly SPX (AM), TP 50% / SL 2x, {'mid' if not f else 'cross'}", run_structure(spec("SPX", M, None, f, ex=dict(take_profit=.5, stop_loss=2)), Q["SPX"]))
for nm, dte, days in (("weekly", W, [4]), ("0DTE", Z, None)):          # entry 11:00 on the fit is the grid point closest to 10:30/11:30 quotes
    for f in (0, 1):
        h = run_structure(spec("SPXW", dte, days, f, t="10:30"), H, end="2023-08-14")
        line(f"{nm}, hourly-trade fit, {'mid' if not f else 'cross'}", h)
        x = A[nm, f].trades.merge(h.trades, on="entry", suffixes=("", "_h"))
        print(f"   same days {len(x)}: points quotes {x.points.mean():.2f} fit {x.points_h.mean():.2f}, corr {x.points.corr(x.points_h):.3f}; premium {x.premium.mean():.2f} / {x.premium_h.mean():.2f}")
