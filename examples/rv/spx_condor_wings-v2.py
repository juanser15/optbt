"""SPX 0DTE iron condor by wing width, in points and percent of account, computed straight from the quotes (no backtest engine).
Strikes picked by delta on the 10:00 quotes, entry on the 10:01 quotes, exit on the 15:50 quotes or cash settlement.
Usage: python spx_condor_wings-v2.py MINUTE_DIR MARKET_DIR OUT.parquet"""
import sys
import warnings

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore
from optbt.intraday.engine import MinuteContext

warnings.filterwarnings("ignore")
st, R = MinuteStore(sys.argv[1], sys.argv[2]), []
for day in st.days("SPXW"):
    s = st.session("SPXW", day)
    c = MinuteContext(s, 30, 1e6, {}, {}, {}).chain(0)
    c = c[c.delta.notna() & (c.age <= 5)]
    out, F = min(380, s.end - 10), s.F[0]
    for d in (0.10, 0.15, 0.20):
        P, C = c[c["type"] == "P"], c[c["type"] == "C"]
        sp, sc = (P.delta.abs() - d).abs().idxmin(), (C.delta.abs() - d).abs().idxmin()
        for w in (5, 10, 25, 50, 100):
            lp = (P.strike[P.strike < P.strike[sp]] - (P.strike[sp] - w)).abs().idxmin()      # always beyond the short strike
            lc = (C.strike[C.strike > C.strike[sc]] - (C.strike[sc] + w)).abs().idxmin()
            legs = [(sp, -1), (lp, 1), (sc, -1), (lc, 1)]
            mid = lambda m: sum(-q * (s.bid[i, m] + s.ask[i, m]) / 2 for i, q in legs)
            credit = sum(-q * (s.bid[i, 31] if q < 0 else s.ask[i, 31]) for i, q in legs)            # sell bid, buy ask
            debit = sum(-q * (s.ask[i, out] if q < 0 else s.bid[i, out]) for i, q in legs)           # buy back, sell wings
            K = [s.contracts.strike[i] for i, _ in legs]
            S = s.settle
            sett = max(K[0] - S, 0) - max(K[1] - S, 0) + max(S - K[2], 0) - max(S - K[3], 0)
            R.append(dict(day=day, delta=d, width=w, F=F[30], put_dist=F[30] - K[0], call_dist=K[2] - F[30], w_put=K[0] - K[1],
                          w_call=K[3] - K[2], iv=float(c.loc[(c.strike - F[30]).abs().idxmin(), "iv"]), credit_mid=mid(31), credit=credit,
                          pnl_mid=mid(31) - mid(out), pnl_cross=credit - debit, exp_mid=mid(31) - sett, exp_cross=credit - sett,
                          hi=np.nanmax(F[31:out + 1]) - F[30], lo=np.nanmin(F[31:out + 1]) - F[30], move=F[out] - F[30],
                          strikes="/".join(f"{k:.0f}" for k in (K[1], K[0], K[2], K[3]))))
D = pd.DataFrame(R)
D.to_parquet(sys.argv[3])

# ---- percent of account: every condor is sized so its maximum loss (width - credit + fees) is RISK of the account
RISK, FEE = 0.01, 4 * 0.0065          # 1% a day; $0.65 per contract, four legs, in index points per side
assert (D.w_put > 0).all() and (D.w_call > 0).all()
W = D[["w_put", "w_call"]].max(axis=1)
D["range"] = D.hi - D.lo
fills = {("cross", "expiry"): (D.credit, D.exp_cross - FEE, FEE), ("mid", "expiry"): (D.credit_mid, D.exp_mid - FEE, FEE),
         ("cross", "15:50"): (D.credit, D.pnl_cross - 2 * FEE, 2 * FEE), ("mid", "15:50"): (D.credit_mid, D.pnl_mid - 2 * FEE, 2 * FEE)}
for (f, x), (cr, pts, fee) in fills.items():
    D[f"pts|{f}|{x}"], D[f"ret|{f}|{x}"] = pts, RISK * pts / (W - cr + fee)
D.to_parquet(sys.argv[3])

one = D[(D.delta == 0.15) & (D.width == 5)].set_index("day")
rng = one.range / one.F
win = {"ALL": (one.index[0], one.index[-1])}
for n in (20, 30):                                                            # calmest stretch by intraday range only, never by P&L
    v = rng.rolling(n).mean(); i = rng.index.get_loc(v.idxmin()); win[f"CALM{n}"] = (rng.index[i - n + 1], rng.index[i])


def stats(r):
    e = np.r_[1.0, (1 + r).cumprod()]
    return dict(n=len(r), total=100 * (e[-1] - 1), cagr=100 * (e[-1] ** (252 / len(r)) - 1), vol=100 * r.std() * 252 ** .5,
                sharpe=r.mean() / r.std() * 252 ** .5, maxdd=100 * (e / np.maximum.accumulate(e) - 1).min(), skew=r.skew(),
                win=100 * (r > 0).mean(), worst=100 * r.min(), best=100 * r.max())


pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for name, (a, b) in win.items():
    q = D[(D.day >= a) & (D.day <= b)]
    print(f"\n===== {name} {a:%Y-%m-%d} {b:%Y-%m-%d} average range {100 * rng[a:b].mean():.2f}%")
    for f, x in fills:
        o = []
        for (d, w), g in q.groupby(["delta", "width"]):
            g = g.sort_values("day"); o.append(dict(delta=d, width=w, credit=g.credit.mean(), credit_mid=g.credit_mid.mean(), pts=g[f"pts|{f}|{x}"].mean(), sum_pts=g[f"pts|{f}|{x}"].sum(), **stats(g[f"ret|{f}|{x}"].reset_index(drop=True))))
        print(f"-- fills: {f}, exit: {x}"); print(pd.DataFrame(o).round(2).to_string(index=False))
