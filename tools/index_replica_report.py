"""summary.json + daily.parquet from cboe_index_replica.py -> one self-contained interactive HTML (Plotly + KaTeX)."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
CONCL = json.loads(Path(sys.argv[3]).read_text()) if len(sys.argv) > 3 else {}
S = json.loads((src / "summary.json").read_text())
D = pd.read_parquet(src / "daily.parquet")
LAB = {"databento": "Replica · Databento daily bars (Mode A)", "cboe": "Replica · Cboe 15:30 quotes (Mode C)"}
NAMES = {"BXM": "Cboe S&P 500 BuyWrite (BXM)", "PUT": "Cboe S&P 500 PutWrite (PUT)",
         "CLL": "Cboe S&P 500 95-110 Collar (CLL)"}


def stats(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    dd = (eq / eq.cummax() - 1).min()
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * np.sqrt(252),
                sharpe=r.mean() / r.std() * np.sqrt(252), max_dd=dd)


payload = {}
for idx in ("BXM", "PUT", "CLL"):
    blocks = []
    for lab in ("databento", "cboe"):
        k = f"{idx}|{lab}"
        if k not in S:
            continue
        j = D[k].dropna()
        s = S[k]
        rep_eq = (1 + j["rep"]).cumprod()
        off_eq = (1 + j["off"]).cumprod()
        yr = (1 + j).resample("YE").prod() - 1
        diff12 = ((1 + j["rep"]).rolling(252).apply(np.prod, raw=True) - (1 + j["off"]).rolling(252).apply(np.prod, raw=True))
        blocks.append(dict(
            lab=lab, label=LAB[lab], first=s["tracking"]["first"], last=s["tracking"]["last"],
            trades=s["replica"]["trades"], corr_d=s["tracking"]["corr_daily"], corr_m=s["tracking"]["corr_monthly"],
            te=s["tracking"]["te_daily_ann"], te_m=s["tracking"]["te_monthly_ann"],
            rep=stats(j["rep"]), off=stats(j["off"]),
            dates=[d.strftime("%Y-%m-%d") for d in j.index], rep_eq=rep_eq.round(5).tolist(), off_eq=off_eq.round(5).tolist(),
            years=[str(d.year) for d in yr.index], yr_rep=yr["rep"].round(5).tolist(), yr_off=yr["off"].round(5).tolist(),
            diff12=[None if not np.isfinite(x) else round(float(x), 5) for x in diff12.values]))
    payload[idx] = dict(name=NAMES[idx], blocks=blocks, concl=CONCL.get(idx))

html = (Path(__file__).with_name("index_replica_template.html")).read_text()
out.write_text(html.replace("/*__DATA__*/null", json.dumps(payload)))
print(out, out.stat().st_size)
