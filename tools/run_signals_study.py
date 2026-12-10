"""Step 2 of the signals study (after tools/prereg_signals_study.py vN): runs it on causal features, completes the
registrations in registry/registry.jsonl and writes runs/signals-study-vN/."""
import pickle
import sys
from pathlib import Path

import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.signals import run_study, with_ranks
from optbt.signals.surface import surface_features
from optbt.spec.strategy import RollDates

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/signals-study-v1")
if OUT.exists():
    sys.exit(f"{OUT} exists: pick the next version")
SP = Path("/home/claude/spyth")
store = ChainStore("store", cache_dir="store/cache")
market = MarketData("store")
F = with_ranks(surface_features(store, market))
legacy = {k: float(v[0].ret.sum()) for k, v in pickle.load(open(SP / "sg_results.pkl", "rb"))["RES"].items()}
out = run_study(store, market, Registry(REGISTRY), F, RollDates.from_csv(str(SP / "rolls.csv")),
                version=OUT.name.rsplit("-", 1)[-1], legacy=legacy)
OUT.mkdir(parents=True)
F.to_parquet(OUT / "features.parquet")
out.to_csv(OUT / "results.csv", index=False)
cols = ["name", "tag", "passed", "cagr", "sharpe", "vol", "max_dd", "n_option_trades", "resets", "sum_ret",
        "legacy_sum_ret", "ann_ret_diff_vs_D0", "ci_lo", "ci_hi", "bootstrap_p_le_0"]
print(out[cols].round(4).to_string(index=False))
