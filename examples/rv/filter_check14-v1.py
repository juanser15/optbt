"""14-day condor on real Cboe hourly bid/ask (13:30 and 14:30) against the study's prices at 14:00. Usage: python filter_check14-v1.py CBOE MARKET RUNS_DIR"""
import importlib.util as u, dataclasses, sys
import pandas as pd
from optbt.structures.engine import run_many
from optbt.structures.sources import QuoteHourSource
m = u.spec_from_file_location("r", "examples/rv/filter_runs-v1.py"); r = u.module_from_spec(m); m.loader.exec_module(r)
q = QuoteHourSource(sys.argv[1], "SPXW", sys.argv[2]); J = [(h, k) for k in (3, 14) for h in ("13:30", "14:30")]
R = run_many([r.spec("condor", h, k) for h, k in J], q, "2022-06-01", "2023-08-14"); T = pd.read_parquet(sys.argv[3] + "/trades.parquet"); T["r"] = 100 * T.points / T.max_loss
for k in (3, 14):
    s = T[(T.s == "condor") & (T.t == "14:00") & (T.k == k)].set_index("entry")
    for (h, kk), x in zip(J, R):
        if kk != k: continue
        x = x.trades.set_index("entry"); x["r"] = 100 * x.points / x.max_loss; i = x.index.intersection(s.index); a, b = x.loc[i], s.loc[i]; same = a.expiry == b.expiry; a, b = a[same], b[same]
        print(k, h, "n", len(a), "prima/perdida max: real", round((a.premium / a.max_loss).mean(), 4), "estudio", round((b.premium / b.max_loss).mean(), 4), "| gan % riesgo real", round(a.r.mean(), 2), "estudio", round(b.r.mean(), 2), "corr", round(a.r.corr(b.r), 2), "dif media", round((a.r - b.r).mean(), 2), "err", round((a.r - b.r).std() / len(a) ** .5, 2))
