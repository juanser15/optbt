"""Step 1 of the HMM risk-off study (v5). Usage: python tools/prereg_hmm_riskoff.py vN, commit, then run_hmm_riskoff."""
import sys

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_riskoff import preregister_v5
from optbt.research.studies.hmm_surface import inputs_path, load_regimes

store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_regimes(inputs_path(), store.calendar.normalize().unique())
for e in preregister_v5(Registry(REGISTRY), store, market, states, sys.argv[1]):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
