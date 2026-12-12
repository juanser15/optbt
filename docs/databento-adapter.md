# Databento OPRA adapter (Phase 5)

`optbt/data/adapters/databento.py` turns Meridium's verified OPRA.PILLAR Parquet (one `definition` plus one `cbbo-1m` file per day) into the canonical chain contract (`optbt/data/contract.py`). It is independent of the CBOE adapter: it writes its own store root and its own manifest, and it leaves the CBOE paths unchanged. `ChainStore` reads the `daily` and `all` clocks without any changes.

## Inputs (read only)

| Input | Source | Point-in-time rule |
|---|---|---|
| Option quotes | cbbo-1m Parquet (Meridium lake, SHA-256 checked against `verified.json`) | snapshot at t = last record at or before t, same session |
| Contracts | definition Parquet, standard OSI root only | latest definition in the file |
| Spot | external 1-minute stock bars (Twelve Data via Composio) | close of the bar ending at t |
| Rate r | 1–3m T-bill ETF total return, 21 trading days, closes before the snapshot day | `rate_asof` < day |
| Dividends | SPY ex-date history | only ex-dates before the day; projected to the 3rd Friday of each quarter month using last year's amount for that quarter |

## Conventions
- `cbbo-1m` `ts_recv` marks the end of the minute, so the first regular-session record is 09:31 ET. A record appears only when the BBO changes, so values are carried forward and `quote_age_min` reports how old each one is.
- Prices are int64 with a fixed 1e-9 scale. The reader checks this against the field metadata.
- Clocks:
  - `daily`: 15:30, or 13:15 on half days.
  - `all`: hourly from 10:30 to 15:30, the same as the CBOE store.
  - `1m`: every minute from 09:31 to 16:00. Stored only as day files under `_days/` and never compacted into a year file.
- IV is BSM on the mid price, with a continuous q equivalent to the discrete dividend PV. T = (expiry 16:00 − ts)/365d. IV is NaN when bid = 0. `iv_source = computed_bsm_mid`.
- Put-call parity is a QA check only (`parity_qa`). It is never used to price.
- `oi` is NA because cbbo carries no open interest, and it is not inferred.
- Ingestion is idempotent per day: re-ingesting replaces that day, and the year file is rebuilt from the staged days.

## 2025-12-08 validation (SPY, 10,450 contracts, 34 expiries)

| Clock | Rows | Time | Peak RSS | Store | IV coverage | \|F_parity/F_model − 1\| median |
|---|---|---|---|---|---|---|
| daily | 10,450 | 3.3 s | 1.9 GB | 0.7 MB | 93.1% | 4.3 bps |
| all | 62,700 | 4.0 s | 1.9 GB | 3.7 MB | 93.0% | 3.8 bps |
| 1m | 4,075,218 | 56 s | 3.6 GB | 193 MB | 93.6% | 3.8 bps |

The source cbbo file is 216 MB for 38 roots. Reading it with an early `instrument_id` filter takes 1.7 s.

Optimizations so far:
- An integer minute-of-day replaced `strftime` over 4M rows: 27 s → 0.8 s.
- Building in grid blocks, categorical labels and 50 bisection steps cut 1m from 5.9 GB / 138 s to 3.6 GB / 56 s, with identical output.

## Five-day validation (2025-12-08 to 12-12, raw DBN path)
Each day goes through the same steps:
1. Download the raw journal files through a temporary Drive URL.
2. Check SHA-256 and size against `state_03A.json` / `state_03FULL.json`.
3. Run `extract_dbn`, a streamed decode with an `instrument_id` filter, to get the SPY subset.
4. Delete the raw files.
5. Ingest the `daily`, `all` and `1m` clocks.

On 2025-12-08, the DBN path and Meridium's Parquet path give identical definitions and quotes (`test_dbn_extract_matches_meridium_parquet`).

| Day | cbbo raw | Download | Extract | SPY subset | daily / all / 1m | IV cov. | Parity med. |
|---|---|---|---|---|---|---|---|
| 12-09 | 999 MB | 40 s | 10 s | 35 MB | 2.0 / 2.8 / 57 s | 93.8% | 8.0 bps |
| 12-10 | 1,019 MB | 43 s | 11 s | 36 MB | 1.9 / 3.2 / 57 s | 94.3% | 9.1 bps |
| 12-11 | 1,063 MB | 49 s | 10 s | 36 MB | 1.9 / 3.3 / 56 s | 94.0% | 9.3 bps |
| 12-12 | 1,093 MB | 49 s | 11 s | 36 MB | 2.4 / 4.0 / 60 s | 94.0% | 4.3 bps |

About 2 minutes per day end to end, and the download dominates. The `all`/`daily` clocks alone take about 65 s per day.

L1 coverage verified in the journals: cbbo-1m + definition `raw_verified` from 2025-12-08 to 2026-12-04, 249 days (03A plus FULL).

## December 2025 (17 sessions, 2025-12-08 to 12-31)
- The store holds 1,041,390 rows on the `all` clock, plus `daily` and `1m`. Each day takes about 100–130 s end to end; Dec 24 took 60 s.
- Dec 24 half day: snapshots run 10:30–12:30 plus 13:15. The stock closes at 13:00, so the 13:15 spot is the last 1-minute close. `bars_file` uses `max_age: 15min`, and anything older than that is rejected.
- The Dec 19 monthly expiry rolls out of the chain with no breaks. Each day carries 30–35 expiries and 9,760–10,924 contracts.
- ATM30 ranges from 11.0% to 14.4% and rises on down days. The Dec 10 FOMC compresses it from 13.8% to 12.7%. Realized vol over the month was 8.9%.
- Parity medians run 2.5–9.3 bps per day. IV coverage is 89–94%, lower in the holiday week. 95% of quotes are at most 0–6 minutes old.
- Report: `databento-spy-dec2025-validation-v1.html`.

## Rate source: FRED DTB3 vs the T-bill ETF proxy (December 2025)
`rate: {source: series_file, units: tbill_discount, days: 91}` converts the discount rate to a continuous rate with $r=-\ln(1-d\,\tfrac{91}{360})/\tfrac{91}{365}$.

| | T-bill ETF proxy | DTB3 |
|---|---|---|
| Rate level | 3.56–4.40% | 3.60–3.71% |
| Day-to-day std | 33.5 bp | 2.4 bp |
| Parity residual, daily median (mean) | 5.0 bps | 8.4 bps |

The options imply a higher funding rate than T-bills:
- by tenor: 4.23% at 2w–6w, 4.16% at 6w–3m, about 3.95% at 3m–1y and 3.79% at 1y–2y;
- daily at 2w–3m: 3.9–4.5%, about 55 bp above DTB3 at short tenors.

This is the known gap between box/financing rates and T-bills, not a pipeline error. The ETF proxy looked better only because its noise happened to sit near that level.

Default: an official, point-in-time series (DTB3) prices the chain. Each day's manifest also records the parity-implied funding rate as QA (`implied_rate_2w_3m`); it is never used to price. Impact: 55 bp of carry is roughly ±0.2 vol points ATM at 30d, with opposite sign for calls and puts.

## Limitations log
1. Long-dated forwards: the parity residual reaches −18 to −73 bps from 2027 onward. Causes: a short-tenor rate applied to 1–2y tenors, and flat dividend projection with no growth. Fix: an official rate curve (FRED, needs the user's connector) and a dividend growth model.
2. Dec-2025 expiry: the parity residual is +12.7 bps. The market priced a larger dividend (1.993 paid) than the point-in-time forecast (1.966).
3. American exercise is ignored in IV. This matters for deep ITM puts and for calls just before ex-dates.
4. Spot has no NBBO, so `spot_bid = spot_ask` = bar close.
5. The rate proxy depends on the T-bill ETF's distributions, which are monthly and lumpy.
6. There is no CBOE/L1 overlap (CBOE ends 2023-08, L1 starts 2025-12). Reconciliation against CBOE is only possible on L0 (2013–2021, trades OHLCV, no quotes). That step is still pending.
7. The rate is DTB3 (official). Option-implied funding runs about 40–60 bp above it at short tenors; the parity-implied rate is recorded as QA.
8. Statistics/open interest come from a later adapter. OHLCV-derived OI is not allowed.
