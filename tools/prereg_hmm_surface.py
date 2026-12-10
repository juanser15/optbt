"""Step 1 of the HMM surface study (v3): preregister 25 (tenor, delta) cells + 25 always-call references.
Usage: python tools/prereg_hmm_surface.py vN   (then commit the registry, then run tools/run_hmm_surface.py)"""
import sys

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_surface import inputs_path, load_regimes, preregister_v3, richness
from optbt.research.studies.signals import with_ranks
from optbt.signals.surface import surface_features

store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
R = richness(with_ranks(surface_features(store, market)))
for e in preregister_v3(Registry(REGISTRY), store, market, states, R, sys.argv[1]):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
