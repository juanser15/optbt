# Intraday & weekly (Systematic tab)

Test any option structure without writing code: legs, days to expiry, entry time and weekdays, exits, event filters, fills, size, period.

Data
- **SPX 1-minute bid/ask**: 2025-12-09 onwards. Sessions from 2026-09-04 are reserved for a final check and hidden.
- **SPX hourly, 2013-04 onwards**: OPRA hourly *trade* bars. No bid/ask exists in this set, so a forward and a smile are fitted to each hour's trades
  (`tools/build_hour_smiles.py`) and options are priced off that fit. Half-spreads are the 2026 ones for every year (`tools/build_half_spreads.py`),
  which is probably too cheap for the early years. Only PM-settled SPXW expiries; third-Friday weeklies are missing until SPXW listed them.

Checks (15 delta condor, wings 0.5% away, 2025-12-09 to 2026-09-03, same trades on both sets)

| | premium quotes / hourly | points per trade quotes / hourly | correlation |
|---|---|---|---|
| Weekly, held to expiry | 7.80 / 7.59 | -0.30 / -0.50 | 0.997 |
| 0DTE, held to expiry | 4.59 / 4.73 | 0.65 / 0.97 | 0.991 |
| 0DTE, take profit 0.5x and stop 1x | 4.59 / 4.73 | -0.44 / -0.12 | 0.515: do not use hourly data for this |

Rules: strikes are chosen on the prices standing at the entry time; minute data fills one minute later. Exits are checked at mid and filled at the next
quote. Trades held to expiry settle on the official close. Events are calendar dates known in advance (`optbt/events.py`); Fed chair dates are speeches
from 2020 only, plus the 2026 testimony. CAGR and Sharpe use 252 days and subtract no cash rate.
