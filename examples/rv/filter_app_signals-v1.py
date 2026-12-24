"""Write the conditions as signal files for the app (date,value; the date is the close the value uses). Usage: python filter_app_signals-v1.py COND.parquet OUTDIR"""
import sys
from pathlib import Path
import pandas as pd
C = pd.read_parquet(sys.argv[1]); o = Path(sys.argv[2])
for c, n in dict(slope="pendiente-corta-percentil", skew="skew-percentil", level="vol-implicita-percentil", rich="implicita-vs-realizada-percentil", letf="letf-percentil", dix="dix-percentil", illiq="iliquidez-percentil").items():
    (100 * C[c].dropna()).round(3).rename("value").to_csv(o / f"{n}.csv", index_label="date")
for c, n in dict(vc="flujo-vol-control", cta="flujo-cta", pens="fin-de-mes").items():
    C[c].dropna().rename("value").to_csv(o / f"{n}.csv", index_label="date")
