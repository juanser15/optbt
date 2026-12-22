"""Where the overlay's return comes from. Same arguments as overlay_portfolio-v1.py, OUT is a png."""
import importlib.util as u, sys
import numpy as np, pandas as pd
m = u.spec_from_file_location("o", "examples/rv/overlay_portfolio-v1.py"); o = u.module_from_spec(m); m.loader.exec_module(o)
rows = []
for r, ok, nm, k in ((o.r0, lambda a, q: a, "0DTE", 1), (o.r2, lambda a, q: ~a & (q >= 1 / 3), "2d", .5)):
    t = r.trades.copy(); t = t[ok(o.prev(o.rg, t.entry).astype(bool), o.prev(o.gx, t.entry))]
    c = r.contrib.groupby("id").ret.sum(); t["ret"] = 3 * t.id.map(c); t["k"] = nm; t["ror"] = (t.points - 0) / t.max_loss; rows.append(t)
T = pd.concat(rows); print(T.columns.tolist())
print(T.groupby("k").agg(n=("ret", "size"), win=("ret", lambda x: (x > 0).mean()), avg=("ret", "mean"), tot=("ret", "sum"), best=("ret", "max"), worst=("ret", "min"), ror=("ror", "mean"), prem=("premium", "mean"), ml=("max_loss", "mean")).round(4).to_string())
T["y"] = pd.to_datetime(T.entry).dt.year; print(T.pivot_table(index="y", columns="k", values="ret", aggfunc=["size", "sum"]).round(3))
c = 3 * o.con; e = o.B["IEF"]
print("suma simple: condors", round(c.sum(), 3), "base", round(e.sum(), 3), "comprobacion", abs((o.R["Portafolio + condors"] - c - e)).max())
W = pd.DataFrame(dict(c=c, e=e)).resample("ME").sum(); print("mejores meses", (100 * W.c.nlargest(5)).round(1).to_dict()); print("peores", (100 * W.c.nsmallest(5)).round(1).to_dict())
print("peores dias condors", (100 * c.nsmallest(6)).round(2).to_dict())
S = o.px("SPY"); I = o.px("IEF"); w = np.where(o.off, 0, .25); print("risk-on % dias", 1 - o.off.mean(), "aporte SPY", (w * S).sum(), "aporte IEF", ((1 - w) * I).sum(), "CAGR IEF", o.st(I)["cagr"], "SPY en risk-on/off anual", S[~o.off].mean() * 252, S[o.off].mean() * 252)
print("nocional por 100k a 3%: ", (3000 / (T.max_loss * 100) * T.spot * 100 / 1e5).groupby(T.k).mean().to_dict())
V = o.R["VBINX (60/40)"]; print("VBINX + condors", {a: round(b, 3) for a, b in o.st(V + c).items()})
