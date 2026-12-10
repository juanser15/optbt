"""Step 1 of the signals study: write its preregistrations to registry/registry.jsonl from a committed tree.
Usage: python tools/prereg_signals_study.py vN   (then commit the registry, then run tools/run_signals_study.py)"""
import sys
from pathlib import Path

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.signals import preregister_study, with_ranks
from optbt.signals.surface import surface_features
from optbt.spec.strategy import RollDates

version = sys.argv[1]
SP = Path("/home/claude/spyth")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
F = with_ranks(surface_features(store, market))
for e in preregister_study(Registry(REGISTRY), store, market, F, RollDates.from_csv(str(SP / "rolls.csv")), version):
    print(e["name"], e["config_hash"], e["code_version"], e["sha"][:12])
