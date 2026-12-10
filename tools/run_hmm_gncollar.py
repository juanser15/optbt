"""Step 2 of the gamma-neutral collar study: python tools/run_hmm_gncollar.py runs/hmm-gncollar-vN."""
import json
import sys
from pathlib import Path

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import code_version
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_gncollar import END, START, run_v6
from optbt.research.studies.hmm_surface import inputs_path, load_regimes
from optbt.research.studies.signals import with_ranks
from optbt.signals.surface import surface_features

OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; pick a new -vN")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
F = with_ranks(surface_features(store, market))
T, A = run_v6(store, market, Registry(REGISTRY), states, F, version=OUT.name.rsplit("-", 1)[-1])
OUT.mkdir(parents=True)
T.to_csv(OUT / "summary.csv", index=False)
A.to_parquet(OUT / "accounts.parquet")
(OUT / "meta.json").write_text(json.dumps({"start": START, "end": END, "code_version": code_version(), "spy": T.attrs["spy"],
                                           "data_version": store.data_version, "market_version": market.version}, indent=1))
print(T.round(4).to_string(index=False))
