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

## Limitations log
1. Long-dated forwards: the parity residual reaches −18 to −73 bps from 2027 onward. Causes: a short-tenor rate applied to 1–2y tenors, and flat dividend projection with no growth. Fix: an official rate curve (FRED, needs the user's connector) and a dividend growth model.
2. Dec-2025 expiry: the parity residual is +12.7 bps. The market priced a larger dividend (1.993 paid) than the point-in-time forecast (1.966).
3. American exercise is ignored in IV. This matters for deep ITM puts and for calls just before ex-dates.
4. Spot has no NBBO, so `spot_bid = spot_ask` = bar close.
5. The rate proxy depends on the T-bill ETF's distributions, which are monthly and lumpy.
6. There is no CBOE/L1 overlap (CBOE ends 2023-08, L1 starts 2025-12). Reconciliation against CBOE is only possible on L0 (2013–2021, trades OHLCV, no quotes). That step is still pending.
7. Statistics/open interest come from a later adapter. OHLCV-derived OI is not allowed.
