# Rebuilding the processed data from the Drive originals

Nothing derived is in GitHub. Order (about 3 hours on 2 cores, 7 GB RAM; originals are read only):

1. Daily bars, one file per month (OPRA05 + OPRA08 `ohlcv-1d`, checked by size and sha256):
   `python tools/build_eq_month.py RAW DATA/month2 --sha SHA --bytes N --max-dte 400`
2. Forwards: `python tools/build_eq_forwards.py DATA/month2 DATA/prep2`
3. Market files `MARKET/<ROOT>.csv` (Date, Close, Dividends) for SPY, QQQ, IWM, SPX, IRX; SPXD.csv = SPX with 10x SPY dividends.
4. Systematic stores: `python tools/build_bar_store_from_month.py --base DATA --market-csv MARKET --root SPY --out stores/SPY`
   (SPXW: add `--spot-root SPXD --european --max-dte 200`).
5. Minute quotes, one file per day (OPRA03/03A `cbbo-1m`):
   `python tools/build_minute_day.py RAW MIN --sha SHA --bytes N --market MARKET`; then write `MIN/RESERVED.json`.
6. Costs by tenor: `python tools/build_minute_costs.py MIN MARKET DATA/costs_tenor_2026.parquet`

Check: `python tools/cboe_index_replica.py --store db=stores/SPY --idx CBOE_DIR --out OUT` must meet
`research/validation/prereg-index-v1.md`, with and without `--european`.

App: `python -m optbt.cli web --store SPY=stores/SPY ... --multi DATA --minute MIN --market MARKET`

Cboe hourly quotes: `python tools/build_cboe_hours.py RAW OUT SPXW,SPX`, then `python tools/build_half_spreads_by_year.py OUT SPXW HOURLY/half_spread_SPXW.json`;
`python tools/trim_cboe_store.py OUT SMALL` makes the packaged copy. The market folder also needs `SET.csv` (Cboe SET_History.csv, columns DATE,SET).
