"""Export the signals study's daily overlay returns (no registry write) and check them against the recorded
results: every strategy's sum must equal sum_ret in runs/signals-study-v2/results.csv within 1e-9.

python tools/export_signals_returns.py --out runs/signals-returns-v1 [--source runs/signals-study-v2]"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import code_version
from optbt.research.studies.signals import daily_returns
from optbt.spec.strategy import RollDates

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--source", default="runs/signals-study-v2")
a = ap.parse_args()
OUT, SRC = Path(a.out), Path(a.source)
if OUT.exists():
    sys.exit(f"{OUT} exists: pick the next version")
store = ChainStore("store", cache_dir="store/cache")
market = MarketData("store")
F = pd.read_parquet(SRC / "features.parquet")  # the exact (ranked) features the study ran on
R = daily_returns(store, market, F, RollDates.from_csv("/home/claude/spyth/rolls.csv"))
ref = pd.read_csv(SRC / "results.csv").set_index("name")
diff = {n: abs(float(R[n].sum()) - float(ref.loc[n, "sum_ret"])) for n in R}
worst = max(diff.values())
print(json.dumps({k: f"{v:.2e}" for k, v in diff.items()}, indent=1))
if worst > 1e-9:
    sys.exit(f"max |sum diff| {worst:.3e} > 1e-9: not exported")
OUT.mkdir(parents=True)
R.to_parquet(OUT / "returns.parquet")
trades = {n: int(ref.loc[n, "n_option_trades"]) + int(ref.loc[n, "n_stock_trades"]) for n in R}
meta = dict(tag="export", source=str(SRC), code_version=code_version(), check_max_abs_sum_diff=worst,
            trades=trades, tags={n: str(ref.loc[n, "tag"]) for n in R})
(OUT / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
print(f"wrote {OUT} (max |sum diff| {worst:.2e})")
