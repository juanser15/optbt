"""Is the 3% overlay sized right, and do real bid/ask quotes give the same condor returns as the study's prices? First five arguments as in overlay_portfolio-v1.py, then CBOE_STORE MINUTE_STORE"""
import importlib.util as u, sys
import numpy as np, pandas as pd
from optbt.intraday.data import MinuteStore
from optbt.structures.sources import MinuteSource, QuoteHourSource
cb, mn = sys.argv[6:8]; sys.argv = sys.argv[:6] + ["x"]
m = u.spec_from_file_location("o", "examples/rv/overlay_portfolio-v1.py"); o = u.module_from_spec(m); m.loader.exec_module(o)


def pick(r0, r2):
    X = []
    for r, ok, k in ((r0, lambda a, q: a, "0DTE"), (r2, lambda a, q: ~a & (q >= 1 / 3), "2d")):
        t = r.trades; X.append(t[ok(o.prev(o.rg, t.entry).astype(bool), o.prev(o.gx, t.entry))].assign(k=k))
    return pd.concat(X)


T = pick(o.r0, o.r2)
T["risk"] = 3 * (T.max_loss * 100 + 2.6) * T.lots / 1e5; T["chk"] = 3 * T.pnl / 1e5
print(T[["lots", "pnl", "max_loss", "ret"]].describe().round(4).to_string() if "ret" in T else T[["lots", "pnl", "max_loss"]].describe().round(4).to_string())
n0 = {r: getattr(x.daily, "nav", pd.Series([np.nan])).iloc[[0, -1]].tolist() for r, x in (("r0", o.r0), ("r2", o.r2))}; print("nav", n0)
out = {}
D = o.days; op = pd.Series(0.0, D)
for t in T.itertuples():
    b = 3.0 if t.k == "0DTE" else 1.5; op[(D >= pd.Timestamp(t.entry)) & (D <= pd.Timestamp(t.exit))] += b
print("riesgo abierto % de la cuenta: max", op.max(), "media", op.mean(), op.value_counts().to_dict())
for nm, s, a, z in (("Cboe bid/ask real por hora", lambda: QuoteHourSource(cb, "SPXW", o.mk), "2023-01-01", "2023-08-14"), ("Databento bid/ask por minuto", lambda: MinuteSource(MinuteStore(mn, o.mk, open_reserved=True), "SPXW"), "2025-12-09", "2026-12-04")):
    try: q = o.run_many([o.g.spec("14:00", "larga 5 delta", ten=0), o.g.spec("14:00", "larga 5 delta", ten=2)], s(), a, z)
    except Exception as e: print(nm, "ERR", repr(e)); continue
    A, B = pick(*q), T[(T.entry.astype(str) >= a) & (T.entry.astype(str) <= z)]
    for k in ("0DTE", "2d"):
        i, j = A[A.k == k].drop_duplicates("entry").set_index("entry"), B[B.k == k].drop_duplicates("entry").set_index("entry"); c = i.index.intersection(j.index)
        f = lambda x: f"n={len(x)} prima={x.premium.mean():.2f} perdida max={x.max_loss.mean():.1f} gana={(x.points > 0).mean():.0%} pts/riesgo={(x.points / x.max_loss).mean():+.2%} suma 3%={(x.points / x.max_loss).sum() * (3 if k == '0DTE' else 1.5):+.1f}%"
        out[nm, k] = (i.loc[c], j.loc[c])
        print(nm, k, "| real:", f(i.loc[c]), "| estudio:", f(j.loc[c]))
import pickle; pickle.dump(dict(T=T, out=out), open("/home/claude/val/z/sizing.pkl", "wb"))
