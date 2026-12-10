"""Step 1 of the gamma-neutral collar study (v6). Usage: python tools/prereg_hmm_gncollar.py vN, commit, then run."""
import sys

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_gncollar import preregister_v6
from optbt.research.studies.hmm_surface import inputs_path, load_regimes
from optbt.research.studies.signals import with_ranks
from optbt.signals.surface import surface_features

store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
F = with_ranks(surface_features(store, market))
for e in preregister_v6(Registry(REGISTRY), store, market, states, F, sys.argv[1]):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
