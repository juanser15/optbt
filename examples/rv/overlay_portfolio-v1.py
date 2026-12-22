"""25% SPY in risk-on (0% in risk-off), the rest in Treasuries, plus the frozen condor rule at 3% risk per trade as an overlay. Jan 2023 to 4 Dec 2026.
ETF trades at the next open after the regime close, monthly and on every switch, 1 basis point of cost; dividends included. The condors use the portfolio as margin.
Usage: python overlay_portfolio-v1.py HOURLY MARKET REGIME.csv MGEX.csv ETF.parquet OUT.pkl"""
import importlib.util as u
import pickle
import sys

import numpy as np
import pandas as pd

from optbt.structures.engine import run_many
from optbt.structures.sources import HourSource

m = u.spec_from_file_location("g", "examples/rv/regime_condor_study-v1.py"); g = u.module_from_spec(m); m.loader.exec_module(g)
hr, mk, rf, gf, ef, out = sys.argv[1:7]
rg = pd.read_csv(rf, parse_dates=["date"]).set_index("date").riskOff.astype(bool)
gx = pd.read_csv(gf, parse_dates=["d"]).set_index("d").rk
prev = lambda s, d: s.to_numpy()[s.index.searchsorted(pd.DatetimeIndex(d)) - 1]
src = HourSource(hr, "SPXW", mk, open_reserved=True)
r0, r2 = run_many([g.spec("14:00", "larga 5 delta", ten=0), g.spec("14:00", "larga 5 delta", ten=2)], src, "2023-01-01", "2026-12-04")
days = r0.daily.index
con, n = pd.Series(0.0, days), 0
for r, ok in ((r0, lambda o, q: o), (r2, lambda o, q: ~o & (q >= 1 / 3))):
    c = r.contrib.assign(e=lambda x: x.id.map(r.trades.set_index("id").entry))
    c["e"] = c.e.fillna(c.groupby("id").day.transform("min"))
    c = c[ok(prev(rg, c.e).astype(bool), prev(gx, c.e))]
    con = con.add(c.groupby("day").ret.sum(), fill_value=0.0); n += c.id.nunique()
con = con.reindex(days)
E = pd.read_parquet(ef)
f = lambda s: (lambda d: d.assign(o=d.o * d.a / d.c))(E[s].dropna())               # total-return open and close
off = pd.Series(prev(rg, days).astype(bool), days)


def base(bond, w_on=.25, w_off=0.0, bp=1.0):
    S, X = f("SPY"), f(bond)
    u_s = u_b = 0.0; nav = 1.0; o = []; last = None
    for d in days:
        w = w_off if off[d] else w_on
        v = u_s * S.o[d] + u_b * X.o[d] if last is not None else nav
        if last is None or w != last[0] or d.month != last[1]:
            t = w * v / S.o[d]; b = (1 - w) * v / X.o[d]
            v -= (abs(t - u_s) * S.o[d] + abs(b - u_b) * X.o[d]) * bp / 1e4 if last is not None else 0.0
            u_s, u_b, last = w * v / S.o[d], (1 - w) * v / X.o[d], (w, d.month)
        o.append(u_s * S.a[d] + u_b * X.a[d])
    s = pd.Series(o, days); return s / s.shift(fill_value=1.0) - 1


px = lambda s: (lambda a, z: a.reindex(days) / a.shift().reindex(days) - 1)(E[s].a.dropna(), 0)
cash = px("BIL")
B = {b: base(b) for b in ("IEF", "SHY", "AGG")}
R = {"Portafolio + condors": B["IEF"] + 3 * con, "Portafolio sin condors": B["IEF"], "VBINX (60/40)": px("VBINX"), "Condors 3% solos": 3 * con, "SPY": px("SPY"), "25% SPY siempre + IEF": base("IEF", w_off=.25),
     **{f"{b} + condors": B[b] + 3 * con for b in ("SHY", "AGG")}, **{f"{b} sin condors": B[b] for b in ("SHY", "AGG")}}


def st(r, funded=True):
    e = (1 + r).cumprod(); x = r - cash if funded else r
    return dict(total=e.iloc[-1] - 1, cagr=e.iloc[-1] ** (252 / len(r)) - 1, sharpe=x.mean() / x.std() * 252 ** .5, vol=r.std() * 252 ** .5, dd=(e / e.cummax().clip(lower=1) - 1).min(), peor=r.min())


if __name__ == "__main__":
    print(len(days), days[0].date(), days[-1].date(), "condors", n, "cambios de regimen", int((off != off.shift()).sum() - 1), "cash", st(cash)["cagr"])
    for k, r in R.items(): print(f"{k:26s}", {a: round(float(v), 4) for a, v in st(r, k != "Condors 3% solos").items()})
    cut = pd.Timestamp("2026-09-04"); print("solo prueba final", {k: round(float((1 + r[cut:]).prod() - 1), 4) for k, r in R.items()})
    D = pd.DataFrame(R); print(D[["Condors 3% solos", "Portafolio sin condors", "SPY", "VBINX (60/40)"]].corr().round(2)); M = (1 + D).resample("ME").prod() - 1; print("mensual", M[["Condors 3% solos", "Portafolio sin condors", "SPY"]].corr().round(2).iloc[0].to_dict())
    print(((1 + D).groupby(D.index.year).prod() - 1).round(3).T); print("peores meses SPY"); print(M.nsmallest(5, "SPY")[["SPY", "Portafolio sin condors", "Portafolio + condors", "VBINX (60/40)", "Condors 3% solos"]].round(3))
    pickle.dump(dict(R=R, con=con, off=off, cash=cash, n=n, st={k: st(r, k != "Condors 3% solos") for k, r in R.items()}), open(out, "wb"))
