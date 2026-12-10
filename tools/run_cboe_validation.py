"""Step 2 of the CBOE validation (after tools/prereg_cboe_validation.py vN): completes the registrations in
registry/registry.jsonl and writes runs/cboe-validation-vN/."""
import sys
from pathlib import Path

import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.validation import replicate, run_validation

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/cboe-validation-v1")
if OUT.exists():
    sys.exit(f"{OUT} exists: pick the next version")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
idx = pd.read_parquet("store/external/cboe_indices-v1.parquet")
out = run_validation(store, market, Registry(REGISTRY), idx, version=OUT.name.rsplit("-", 1)[-1])
OUT.mkdir(parents=True)
out.to_csv(OUT / "results.csv")
rep = pd.DataFrame({n: replicate(n, store, market)[0] for n in out.index})
rep.to_parquet(OUT / "replicas.parquet")
print(out[["corr_daily", "corr_monthly", "ann_ret_replica", "ann_ret_index", "ann_ret_diff", "te_ann", "n_common",
           "passed"]].to_string())
