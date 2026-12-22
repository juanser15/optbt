"""SPX short condors by regime, Jan 2023 to 3 Sep 2026: entry hour x exit hour, wing width, tenor. Same price source for everything (hourly trades with fitted
smiles), checked against 1-minute bid/ask where it exists. All at mid, $0.65 a contract, 1% of the account at risk; tenors longer than a day split that 1% across
the open trades. Usage: python regime_condor_study-v1.py HOURLY MINUTE MARKET OUTDIR"""
import sys
from pathlib import Path

import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource, MinuteSource
from optbt.structures.spec import StructureSpec

HOURS = ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00"]
WINGS = {"5 puntos": ("offset", 5), "10 puntos": ("offset", 10), "0,25%": ("offset_pct", .25), "0,5%": ("offset_pct", .5), "1%": ("offset_pct", 1), "2%": ("offset_pct", 2),
         "larga 10 delta": ("delta", .10), "larga 5 delta": ("delta", .05), "larga 2 delta": ("delta", .02)}
TENOR = {0: (0, 0, 0, 1), 1: (1, 1, 4, 1), 2: (2, 2, 5, 2), 3: (3, 3, 5, 3), 7: (7, 5, 9, 5), 14: (14, 12, 17, 10), 21: (21, 18, 25, 15), 30: (30, 26, 37, 21)}


def spec(t="14:00", wing="0,5%", exit_=None, ten=0, d=.15):
    by, w = WINGS[wing]
    L = []
    for ty, s in (("P", -1), ("C", 1)):
        L.append(dict(type=ty, qty=-1, by="delta", value=d))
        L.append(dict(type=ty, qty=1, by=by, value=w) if by == "delta" else dict(type=ty, qty=1, by=by, value=s * w, ref=len(L)))
    a, lo, hi, n = TENOR[ten]
    return StructureSpec.from_dict(dict(root="SPXW", legs=L, dte=dict(target=a, min=lo, max=hi), entry=dict(time=t, max_open=60), size=dict(kind="max_loss", value=1 / n),
                                        exit=dict(mode="time", time=exit_) if exit_ else {}))


def jobs():
    J = {("hora", a, b): spec(a, exit_=None if b == "16:00" else b) for a in HOURS for b in HOURS[1:] + ["16:00"] if b > a}
    J.update({("ala", w, t): spec(t, w) for w in WINGS for t in ("11:00", "14:00")})
    J.update({("plazo", str(k), t): spec(t, "larga 5 delta", ten=k) for k in TENOR for t in ("11:00", "14:00")})
    return J


if __name__ == "__main__":
    hr, mn, mk, out = sys.argv[1:5]
    for nm, s, a in (("hour", HourSource(hr, "SPXW", mk), "2023-01-01"), ("minute", MinuteSource(MinuteStore(mn, mk), "SPXW"), None)):
        J = {k: v for k, v in jobs().items() if nm == "hour" or k[0] != "plazo" or int(k[1]) <= 7}
        R = run_many(list(J.values()), s, a, None)
        pd.concat([r.trades.assign(study=k[0], a=k[1], b=k[2]) for k, r in zip(J, R)], ignore_index=True).to_parquet(Path(out) / f"study_{nm}.parquet")
        pd.concat([r.daily.ret.rename("|".join(k)) for k, r in zip(J, R)], axis=1).to_parquet(Path(out) / f"study_daily_{nm}.parquet")
        pd.concat([r.contrib.assign(k="|".join(k)) for k, r in zip(J, R)], ignore_index=True).to_parquet(Path(out) / f"study_contrib_{nm}.parquet")
        print(nm, len(J), sum(len(r.trades) for r in R), [n for r in R for n in r.notes][:3], flush=True)
