"""Step 1 of the HMM options study: write its preregistrations to registry/registry.jsonl from a committed tree.
Usage: python tools/prereg_hmm_options.py vN [notional|delta]   (then commit the registry, then run tools/run_hmm_options.py)"""
import sys

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_options import events_path, load_states, preregister_hmm

store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_states(events_path(), store.calendar.normalize().unique())
for e in preregister_hmm(Registry(REGISTRY), store, market, states, sys.argv[1],
                        sys.argv[2] if len(sys.argv) > 2 else "notional"):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
