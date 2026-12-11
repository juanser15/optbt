# Connecting data

The engine, `ChainStore`, strategies and reports only read the canonical chain (`optbt/data/contract.py`). Where the data comes from is decided in a YAML file. Each piece is a small source class looked up by name.

```bash
python -m optbt.cli ingest --list-sources
python -m optbt.cli ingest --config examples/ingest/databento-spy-v1.yaml
```

| Kind | Interface | Built-in sources |
|---|---|---|
| chain | `days()`, `load(day) -> (defs, quotes)`, `describe(day)` | `databento_parquet`, `databento_dbn`, `tabular_quotes`, `cboe` (vendor greeks, passed through) |
| spot | `at(grid) -> Series`, `describe()` | `bars_file` |
| rate | `rate(day)`, `asof(day)`, `describe()` | `constant`, `series_file` (e.g. FRED DTB3), `tbill_etf` |
| dividends | `q(ts, expiry, S, T, r) -> array`, `describe(day)` | `none`, `constant_yield`, `exdate_history` |

Normalised frames returned by a chain source (`optbt/data/pipeline.py`):
- `defs`: `instrument_id`, `root`, `expiry` (YYYY-MM-DD), `type` (C/P), `strike` ($), `multiplier`.
- `quotes`: `ts` (naive America/New_York, the time the quote state is observed), `instrument_id`, `bid`, `ask` ($/share, NaN when a side is empty), `bid_sz`, `ask_sz`. An optional `oi` column is passed through; open interest is never inferred.

After that, one shared pipeline builds every chain:
- as-of snapshots (`daily`, `all`, `1m`);
- BSM IV and greeks on the mid;
- parity QA, as a check only;
- the staged store and the manifest, which records each source's `describe()`.

## Adding a provider

```python
# my_sources.py
import pandas as pd
from optbt.data.sources import register

@register("rate", "my_desk_curve")
class MyDeskCurve:
    def __init__(self, path: str):
        self.s = pd.read_csv(path, parse_dates=["date"]).set_index("date").rate_cc
    def rate(self, day):                       # only data dated before the snapshot day
        return float(self.s[self.s.index < pd.Timestamp(day)].iloc[-1])
    def asof(self, day):
        return self.s[self.s.index < pd.Timestamp(day)].index[-1]
    def describe(self):
        return {"source": "my_desk_curve"}
```

Import the module before running, and use `rate: {source: my_desk_curve, path: ...}` in the YAML. A new chain source only has to return the two normalised frames.

The tests in `tests/data/test_sources.py` cover:
- conformance: keys, timezone, crossed quotes and look-ahead;
- the same quotes sent through two different providers giving an identical chain.

Point-in-time rules every source must respect:
- spot at t is the close of the bar ending at t;
- rates and dividends use only data dated before the snapshot day.
