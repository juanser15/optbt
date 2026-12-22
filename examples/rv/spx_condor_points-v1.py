"""SPX 0DTE iron condor in index points, computed straight from the quotes (no backtest engine).
Strikes picked by delta on the 10:00 quotes, entry on the 10:01 quotes, exit on the 15:50 quotes or cash settlement.
Usage: python spx_condor_points-v1.py MINUTE_DIR MARKET_DIR OUT.parquet"""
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
        for w in (25, 50, 100):
            lp, lc = (P.strike - (P.strike[sp] - w)).abs().idxmin(), (C.strike - (C.strike[sc] + w)).abs().idxmin()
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
