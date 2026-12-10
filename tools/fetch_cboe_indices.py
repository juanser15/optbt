"""Download CBOE strategy-index histories once into store/external/cboe_indices-vN.parquet (never run by tests)."""
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

NAMES = ("PUT", "BXM", "BXMD", "PPUT")
URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
out = Path(sys.argv[1] if len(sys.argv) > 1 else "store/external/cboe_indices-v1.parquet")
if out.exists():
    sys.exit(f"{out} exists: pick the next version")
cols = {}
for n in NAMES:
    raw = subprocess.run(["curl", "-sfL", "-m", "60", URL.format(n)], capture_output=True, check=True).stdout.decode()
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [c.strip().upper() for c in df.columns]
    val = [c for c in df.columns if c != "DATE"][0]
    s = pd.Series(pd.to_numeric(df[val], errors="coerce").values, index=pd.to_datetime(df.DATE, format="mixed"), name=n)
    cols[n] = s[~s.index.duplicated()].sort_index().dropna()
    print(n, len(cols[n]), cols[n].index.min().date(), cols[n].index.max().date())
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(cols).to_parquet(out)
print("wrote", out)
