"""Step 2 of the HMM risk-off study: python tools/run_hmm_riskoff.py runs/hmm-riskoff-vN (never overwrites)."""
import json
import sys
from pathlib import Path

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import code_version
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_riskoff import END, START, run_v5
from optbt.research.studies.hmm_surface import inputs_path, load_regimes

OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; pick a new -vN")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
T, A = run_v5(store, market, Registry(REGISTRY), states, version=OUT.name.rsplit("-", 1)[-1])
OUT.mkdir(parents=True)
T.to_csv(OUT / "summary.csv", index=False)
A.to_parquet(OUT / "accounts.parquet")
(OUT / "meta.json").write_text(json.dumps({"start": START, "end": END, "code_version": code_version(), "spy": T.attrs["spy"],
                                           "data_version": store.data_version, "market_version": market.version,
                                           "regimes": str(inputs_path())}, indent=1))
print(T.round(4).to_string(index=False))
