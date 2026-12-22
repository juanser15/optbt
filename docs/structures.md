# Intraday & weekly (Systematic tab)

Test any option structure without writing code: legs, days to expiry, entry time and weekdays, exits, event filters, fills, size, period.

Data
- **1-minute bid/ask, SPX, SPY, QQQ, IWM**: 2025-12-09 onwards; the packaged copy holds expiries up to 7 days (`tools/pack_minutes.py`, prices unchanged,
  quote sizes dropped). Sessions from 2026-09-04 are reserved for a final check and hidden. ETF points are dollars a share; ETF options are American and
  settle in shares: early exercise is not modelled and what expires settles on the official close, which can sit away from the last quote on auction days
  (SPY 2026-06-26: 0.6%). QQQ and IWM have a few days without quotes at entry.
- **SPX hourly bid/ask, June 2012 to 2023-08-14**: Cboe snapshots at 10:30, 11:30, 12:30, 13:30, 14:30, 15:30 and 16:15 (`tools/build_cboe_hours.py`).
  Two sets: SPXW (weekly and daily expiries, settle on the close) and SPX monthlies (stop trading the day before, settle on the official opening
  value, Cboe's SET file). Expirations printed on a Saturday (before 2015) settle on the Friday. The packaged copy holds up to 45 days to expiry.
- **SPX hourly, 2013-04 onwards**: OPRA hourly *trade* bars. No bid/ask exists in this set, so a forward and a smile are fitted to each hour's trades
  (`tools/build_hour_smiles.py`) and options are priced off that fit. Half-spreads are the ones quoted that year (Cboe, 2012-2023); 2024 and 2025 have
  no quotes here and use the 2026 ones. Only PM-settled SPXW expiries; third-Friday weeklies are missing until SPXW listed them.

Check against Cboe quotes, 2013 to August 2023 (15 delta condor, wings 0.5% away, entry 10:30 on quotes and 11:00 on the fit, 1% risk, mid)

| | CAGR quotes / fit | points per trade, same days | correlation |
|---|---|---|---|
| Weekly (Friday to Friday), held | -1.0% / -1.3% | -0.48 / -0.66 | 0.95 |
| 0DTE, held | -1.1% / -1.3% | -0.17 / -0.19 | 0.82 (half an hour apart at entry) |

Correction of 2026-12-22: the four-parameter smile alone overpriced same-day afternoon options in 2025-26 by 5 to 15%. From June 2022 the curve now follows the
traded strikes (`tools/build_hour_knots.py`); against real quotes the implied vol is within 1% at every hour, in 2022-23 and in 2025-26. The tables below predate this fix.

Check against the 2026 minute quotes (15 delta condor, wings 0.5% away, 2025-12-09 to 2026-09-03, same trades on both sets)

| | premium quotes / hourly | points per trade quotes / hourly | correlation |
|---|---|---|---|
| Weekly, held to expiry | 7.80 / 7.59 | -0.30 / -0.50 | 0.997 |
| 0DTE, held to expiry | 4.59 / 4.73 | 0.65 / 0.97 | 0.991 |
| 0DTE, take profit 0.5x and stop 1x | 4.59 / 4.73 | -0.44 / -0.12 | 0.515: do not use hourly data for this |

Exits: take profit and stop compare the mid with the mid at entry (options only), so assuming worse fills never fires a rule by itself. `min_credit` and
`min_credit_pct` skip trades that pay too little, on the credit after the assumed fill.

Market filters: values from closes strictly before the session (`optbt/structures/market.py`): VIX, its 1-year percentile, VIX/VIX3M, realized vol, VIX minus
realized vol, S&P versus its average, n-day return, distance from the 1-year high. `indicators.csv` comes from the Cboe index files. Your own series:
`market/signals/<name>.csv` with date,value; it counts from the next session, expires after 35 days, and no value means no trade.

Delta hedge: trades the forward of the first expiry. Put on and taken off with the options; between, by interval, once a day, or when the package delta leaves a
band, filled one grid step later. Delta uses each leg's own implied vol (no skew adjustment). Cost default 0.15 points per unit for the S&P, 0.01 for ETFs.

Sweep: up to 3 settings and 200 combinations run side by side over the same days; identical to running them one by one. H1/H2 are the Sharpes of the two halves.

Missing data: Cboe lacks 2013-01-08, 2013-01-18, 2013-02-13 and 2020-03-06 (the monthly set five more). A trade expiring on a missing session settles on the
official value of that day. Two closes were corrected against Cboe: 2019-08-12 (2883.75) and 2021-08-11 (4447.70).

Rules: strikes are chosen on the prices standing at the entry time; minute data fills one minute later. Exits are checked at mid and filled at the next
quote. Trades held to expiry settle on the official close. Events are calendar dates known in advance (`optbt/events.py`); Fed chair dates are speeches
from 2020 only, plus the 2026 testimony. CAGR and Sharpe use 252 days and subtract no cash rate.

PDF report: `/api/st/runs/<id>/report.pdf?lang=es|en&compare=<id>,<id>`. The conclusion is written from the numbers of the run (halves, worst trades, sample size).

## Portfolio

`optbt/structures/portfolio.py`. Base: weight `on` in the risk asset, `off` when the signal is in its risk-off state, the rest in the safe asset. The signal is read at the
previous close and traded at the open, with a rebalance at each month start and 1 basis point of cost. An overlay adds a multiple of the daily account return of a saved run,
so the condors are margined by the portfolio and sized on its value each day. `Combo Signals Condor` reproduces the study: 2023-01-03 to 2026-12-04, SPY 25% and size 3,
21.0% CAGR, 1.47 Sharpe, -12.2% drawdown, 785 trades; SPY 50% and size 5, 36.3%, 1.82, -17.5%. The GEX filter uses 33.34 because the study's cut left out the two
sessions that sit exactly on one third.
