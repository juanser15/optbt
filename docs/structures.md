# Intraday & weekly (Systematic tab)

Test any option structure without writing code: legs, days to expiry, entry time and weekdays, exits, event filters, fills, size, period.

Data
- **SPX 1-minute bid/ask**: 2025-12-09 onwards. Sessions from 2026-09-04 are reserved for a final check and hidden.
- **SPX hourly bid/ask, June 2012 to 2023-08-14**: Cboe snapshots at 10:30, 11:30, 12:30, 13:30, 14:30, 15:30 and 16:15 (`tools/build_cboe_hours.py`).
  Two sets: SPXW (weekly and daily expiries, settle on the close) and SPX monthlies (stop trading the day before, settle on the official opening
  value, Cboe's SET file). Expirations printed on a Saturday (before 2015) settle on the Friday. The packaged copy holds up to 45 days to expiry.
- **SPX hourly, 2013-04 onwards**: OPRA hourly *trade* bars. No bid/ask exists in this set, so a forward and a smile are fitted to each hour's trades
  (`tools/build_hour_smiles.py`) and options are priced off that fit. Half-spreads are the ones quoted that year (Cboe, 2012-2023); 2024 and 2025 have
  no quotes here and use the 2026 ones. Only PM-settled SPXW expiries; third-Friday weeklies are missing until SPXW listed them.

Check against Cboe quotes, 2013 to August 2023 (15 delta condor, wings 0.5% away, entry 10:30 on quotes and 11:00 on the fit, 1% risk, mid)

| | CAGR quotes / fit | points per trade, same days | correlation |
|---|---|---|---|
| Weekly (Friday to Friday), held | -1.2% / -1.3% | -0.53 / -0.70 | 0.95 |
| 0DTE, held | -1.1% / -1.3% | -0.17 / -0.19 | 0.82 (half an hour apart at entry) |

Check against the 2026 minute quotes (15 delta condor, wings 0.5% away, 2025-12-09 to 2026-09-03, same trades on both sets)

| | premium quotes / hourly | points per trade quotes / hourly | correlation |
|---|---|---|---|
| Weekly, held to expiry | 7.80 / 7.59 | -0.30 / -0.50 | 0.997 |
| 0DTE, held to expiry | 4.59 / 4.73 | 0.65 / 0.97 | 0.991 |
| 0DTE, take profit 0.5x and stop 1x | 4.59 / 4.73 | -0.44 / -0.12 | 0.515: do not use hourly data for this |

Full-spread fills with a stop: the stop is measured on the credit received, so when wide quotes eat most of the credit it fires at once. Use mid or a
partial spread for monthlies before 2017.

Rules: strikes are chosen on the prices standing at the entry time; minute data fills one minute later. Exits are checked at mid and filled at the next
quote. Trades held to expiry settle on the official close. Events are calendar dates known in advance (`optbt/events.py`); Fed chair dates are speeches
from 2020 only, plus the 2026 testimony. CAGR and Sharpe use 252 days and subtract no cash rate.
