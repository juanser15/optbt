"""SPX condors on real bid/ask only, at mid: entry 14:00 or 14:30, exit 15:30 on the expiry day or held to expiry (16:00). New York time.
Args: HOURLY MARKET REGIME MGEX ETF CBOE_STORE MINUTE_STORE"""
import importlib.util as u, sys, dataclasses
import numpy as np, pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.sources import MinuteSource, QuoteHourSource
cb, mn = sys.argv[6:8]; sys.argv = sys.argv[:6] + ["x"]
m = u.spec_from_file_location("o", "examples/rv/overlay_portfolio-v1.py"); o = u.module_from_spec(m); m.loader.exec_module(o)
SRC = (("2023-01 a 2023-08", QuoteHourSource(cb, "SPXW", o.mk), "2023-01-01", "2023-08-14", ["14:30"]), ("2025-12 a 2026-12", MinuteSource(MinuteStore(mn, o.mk, open_reserved=True), "SPXW"), "2025-12-09", "2026-12-04", ["14:00", "14:30"]))
A = []
for nm, s, a, z, H in SRC:
    J = [(h, x, t) for h in H for x in ("15:30", None) for t in (0, 2)]
    for (h, x, t), r in zip(J, o.run_many([o.g.spec(h, "larga 5 delta", exit_=x, ten=t) for h, x, t in J], s, a, z)):
        T = r.trades; ro, q = o.prev(o.rg, T.entry).astype(bool), o.prev(o.gx, T.entry)
        A.append(T.assign(per=nm, h=h, x=x or "16:00", t=t, take=ro if t == 0 else ~ro & (q >= 1 / 3), rr=T.points / T.max_loss))
A = pd.concat(A); print(A.groupby(["per", "t", "x"]).agg(ex=("exit_m", lambda v: sorted(set(v))[:4]), en=("entry_m", lambda v: sorted(set(v))[:3]), days=("dte", "mean"), why=("why", lambda v: dict(v.value_counts()))).to_string())
f = lambda y, k: pd.Series(dict(n=len(y), gana=(y.rr > 0).mean(), por_riesgo=y.rr.mean(), err=y.rr.std() / len(y) ** .5, peor=y.rr.min(), suma3=y.rr.sum() * (3 if k == 0 else 1.5)))
# only trades present in both exits
A["key"] = A.per + A.h + A.t.astype(str) + A.entry.astype(str); A = A[A.groupby("key").x.transform("nunique") == 2]
print("REGLA"); print(A[A["take"]].groupby(["t", "per", "h", "x"]).apply(lambda y: f(y, y.name[0])).round(4).to_string())
print("TODOS LOS DIAS"); print(A.groupby(["t", "per", "h", "x"]).apply(lambda y: f(y, y.name[0])).round(4).to_string())
C = A[A["take"] & (A.h == "14:30")]; w = np.where(C.t == 0, 3, 1.5)
print("COMBINACION 14:30"); print(C.assign(c=C.rr * w).groupby(["per", "x"]).agg(n=("c", "size"), suma=("c", "sum")).round(2))
for per, y in C.assign(c=C.rr * w / 100).groupby("per"):
    D = o.days[(o.days >= y.entry.min()) & (o.days <= pd.to_datetime(y.exit).max())]
    for x, v in y.groupby("x"): d = v.groupby("exit").c.sum(); d.index = pd.to_datetime(d.index); print(per, x, {k: round(float(q), 3) for k, q in o.st(d.reindex(D).fillna(0), False).items()})
A.drop(columns="legs").to_pickle("/home/claude/val/z/exit1530.pkl")
