"""SPX same-day iron condors: which closing rule? Real 1-minute bid/ask, mid fills, open sessions only (reserved ones stay hidden).
3 entry deltas x 2 wings x 14 rules. Usage: python zdte_exit_rules-v1.py MINUTE_DIR MARKET_DIR OUT.csv"""
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_structure, stats, trade_stats
from optbt.structures.sources import MinuteSource
from optbt.structures.spec import StructureSpec

RULES = {"hold to the close": {}, "close 12:00": dict(mode="time", time="12:00"), "close 14:00": dict(mode="time", time="14:00"), "close 15:30": dict(mode="time", time="15:30"),
         "TP 25%": dict(take_profit=.25), "TP 50%": dict(take_profit=.5), "TP 75%": dict(take_profit=.75), "SL 1x": dict(stop_loss=1), "SL 2x": dict(stop_loss=2), "SL 3x": dict(stop_loss=3),
         "touch": dict(touch=True), "TP 50% + SL 1x": dict(take_profit=.5, stop_loss=1), "TP 50% + SL 2x": dict(take_profit=.5, stop_loss=2), "TP 50% + touch": dict(take_profit=.5, touch=True)}


def three(w):
    src, out = MinuteSource(MinuteStore(sys.argv[1], sys.argv[2]), "SPXW"), []
    load, kept = src.view, {}
    src.view = lambda day, ex: kept.get(day) or kept.setdefault(day, load(day, ex))      # same expiry every time: read each day once
    for d, nm, f in [(d, nm, f) for d in (.10, .15, .20) for nm in RULES for f in (0, 1)]:
            ex = RULES[nm]
            by, v = ("offset", w) if w >= 5 else ("offset_pct", w)
            r = run_structure(StructureSpec.from_dict(dict(root="SPXW", legs=[dict(type="P", qty=-1, by="delta", value=d), dict(type="P", qty=1, by=by, ref=1, value=-v), dict(type="C", qty=-1, by="delta", value=d),
                dict(type="C", qty=1, by=by, ref=3, value=v)], entry=dict(time="10:00"), exit=ex, fills=dict(spread_frac=f, commission=.65), size=dict(kind="max_loss", value=1))), src)
            s, t = stats(r.daily.ret), trade_stats(r.trades)
            n = len(r.daily) // 2
            out.append(dict(delta=d, wing=w, rule=nm, fill="cross" if f else "mid", trades=t["trades"], cagr=s["cagr"], sharpe=s["sharpe"], vol=s["vol"], max_dd=s["max_dd"], skew=s["skew"], win=t["win"], points=t["avg_points"],
                            sharpe_1st=stats(r.daily.ret[:n])["sharpe"], sharpe_2nd=stats(r.daily.ret[n:])["sharpe"]))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        x = pd.DataFrame(sum(ex.map(three, (10, .5)), []))
    x.to_csv(sys.argv[3], index=False)
    print(x[(x.fill == "mid")].groupby("rule", sort=False)[["trades", "cagr", "sharpe", "vol", "max_dd", "skew", "win", "points", "sharpe_1st", "sharpe_2nd"]].mean().round(3).to_string())
    print(x[(x.delta == .15) & (x.wing == .5)].round(3).drop(columns=["delta", "wing"]).to_string(index=False))
    print(x[(x.delta == .15) & (x.wing == 10) & (x.fill == "mid")].round(3).drop(columns=["delta", "wing"]).to_string(index=False))
