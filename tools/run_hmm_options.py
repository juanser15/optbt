"""Step 2 of the HMM options study (after tools/prereg_hmm_options.py vN): runs it, completes the registrations in
registry/registry.jsonl and writes runs/hmm-options-vN/ (summary.csv, returns.parquet, meta.json). Never overwrites."""
import json
import sys
from pathlib import Path

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import code_version
from optbt.research.registry import REGISTRY, Registry
from optbt.research.studies.hmm_options import END, START, events_path, load_states, run_hmm

OUT = Path(sys.argv[1])
if OUT.exists():
    sys.exit(f"{OUT} exists; pick a new -vN")
store, market = ChainStore("store", cache_dir="store/cache"), MarketData("store")
states = load_states(events_path(), store.calendar.normalize().unique())
SIZING = sys.argv[2] if len(sys.argv) > 2 else "notional"
T, R = run_hmm(store, market, Registry(REGISTRY), states, version=OUT.name.rsplit("-", 1)[-1], sizing=SIZING)
OUT.mkdir(parents=True)
T.to_csv(OUT / "summary.csv", index=False)
R.to_parquet(OUT / "returns.parquet")
(OUT / "meta.json").write_text(json.dumps(dict(start=START, end=END, code_version=code_version(),
                                               data_version=store.data_version, market_version=market.version,
                                               events=str(events_path()), sizing=SIZING), indent=1))
print(T.round(4).to_string(index=False))
