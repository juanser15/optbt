"""Step 2 of the HMM surface study (after tools/prereg_hmm_surface.py vN): runs and replays every cell, completes the
registrations and writes runs/hmm-surface-vN/ (summary.csv, accounts.parquet, richness.parquet, meta.json)."""
import json
import sys
from pathlib import Path

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import code_version
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_surface import END, START, inputs_path, load_regimes, richness, run_v3
from optbt.research.studies.signals import with_ranks
from optbt.signals.surface import surface_features

OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; pick a new -vN")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
R = richness(with_ranks(surface_features(store, market)))
T, A = run_v3(store, market, Registry(REGISTRY), states, R, version=OUT.name.rsplit("-", 1)[-1])
OUT.mkdir(parents=True)
T.to_csv(OUT / "summary.csv", index=False)
A.to_parquet(OUT / "accounts.parquet")
R.to_parquet(OUT / "richness.parquet")
(OUT / "meta.json").write_text(json.dumps({"start": START, "end": END, "code_version": code_version(),
                                           "data_version": store.data_version, "market_version": market.version,
                                           "regimes": str(inputs_path())}, indent=1))
print(T.round(4).to_string(index=False))
