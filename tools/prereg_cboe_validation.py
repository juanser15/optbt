"""Step 1 of the CBOE validation: write its preregistrations to registry/registry.jsonl from a committed tree.
Usage: python tools/prereg_cboe_validation.py vN   (then commit the registry, then run tools/run_cboe_validation.py)"""
import sys

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.validation import preregister_validation

store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
for e in preregister_validation(Registry(REGISTRY), store, market, sys.argv[1]):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
