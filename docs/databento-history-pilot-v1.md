# Databento OPRA long-history pilot — SPY, June 2013 (release 07 catalog)

Status 2026-12-14. Research cache only, nothing published to the central lake. Zero Databento requests.

## Access
Files were selected with the kit's `access.py`/`files.jsonl` and downloaded read-only from Drive. Each file's
SHA-256 and size were checked against the catalog, and all five matched:
- ohlcv-1d 54.2 MB
- definition 3 shards, 94.9 MB
- statistics 3.4 MB

## Audit: what already existed and what changed

| Area | State before | Change |
|---|---|---|
| Provider layer | `chain` / `spot` / `rate` / `dividends` sources (`docs/data-sources.md`). Cboe adapter (`cboe-1`) and Databento cbbo-1m + definition adapter (Phase 5, Dec 2025 validated). | Added `optbt/data/adapters/databento_bars.py` for long-history bars and definitions. Cboe untouched. |
| Execution | Quote-based (Mode C/D): side-specific bid/ask fills, spread × fraction + $/contract, 15:30 snapshot. | Added `optbt/engine/bars.py`, Mode A (daily trade bars) with causal fills. |
| Regression | Golden tests plus 363 tests. | 368 pass, 1 skip (raw 2025-12-08 not cached). Cboe results unchanged. |

## Findings that change how the data must be used
1. **OPRA ohlcv-1d is per venue.** Each contract-day has up to 11 bars, one per `publisher_id`, and there is no consolidated close.
   - Median venue-close range is $0.12, against a $0.02 median Cboe spread.
   - Mode A therefore uses the **median of venue closes**, labelled `venue_median_close`. It is a trade price, not a quote.
2. **instrument_id is reused across underlyings within a month.** Filtering by id alone mislabelled 468 of 103,465 rows (PSX, POT, HES, EFA…) as SPY.
   - The join key is now (session day, instrument_id), mapped through the same day's definitions.
   - 102,997 of 102,997 bar rows map, and every symbol agrees with the SDK's own mapping.
3. **2013 definitions carry no multiplier** (null sentinel). Only the standard root `SPY` is kept, flagged `multiplier_source=assumed_standard_root`.
4. **Open interest.** There is one stat_type 9 record per contract-day, published 09:31 ET, so it is usable for a 15:30 decision.
   - It equals the Cboe vendor OI on 23,600 of 23,600 matched contract-days.
5. **Speed.** Decoding with SDK symbol mapping took 272 s per month of bars. Decoding without mapping plus an id prefilter takes 1.3 s.
   - Definitions take 45 s per month at 1.8 GB peak RSS.

## Cross-provider comparison (Test 4) — `reports/databento/xprov-spy-201306-v1.json`
- 20 sessions in both sources.
- Cboe daily store: 23,600 quoted contract-days. Databento: 21,387 traded contract-days. Both: 9,993.
- Databento-only rows have a median DTE of 205. The local Cboe derived store is capped at 119 DTE (extract limit), so this is not a data gap.
- Venue-median close vs Cboe 15:30 mid: median gap $0.065. Only 27% of closes fall inside the 15:30 bid/ask (16% for ATM, DTE ≤ 60).
  - The close comes from a different time and possibly a stale venue. This is the expected and economically important gap, not a bug.

## Same strategy, two execution modes (Test 3) — `reports/databento/put-spread-modeA-vs-modeC-201306-v1.json`
Long 1 SPY Jul-13 164P / short 1 156P (strikes chosen from the independent spot close on the decision day). Decisions on 2013-06-03 and 06-26, both filled on the next session.

| Mode | P&L ($, 1 spread) |
|---|---|
| A — daily trade bars, venue-median close, 5% / $0.01 adverse slip + $0.65 | −7.57 |
| C — Cboe 15:30 quotes, buy at ask / sell at bid + $0.65 | +26.40 |
| C — mid (reference, not executable) | +29.90 |

The sign flips on a single spread. The bar price of the 156P on 06-04 was 1.445, against a 1.52–1.54 quote at 15:30. Bar-based P&L is a research approximation and is never comparable one-for-one with quote-based P&L.

## Causality tests
`tests/engine/test_bars_mode_a.py` checks two things:
- A decision on day t fills only on a bar strictly after t (never the same day, at most `max_wait` sessions later).
- Changing later bars leaves earlier fills and marks bit-identical.

`tests/data/test_databento_bars.py` checks the (day, id) join.

## Not done yet / blockers
- **Replit cannot reach the lake.** The Repl's rclone config only has `cboe:` (OneDrive). `meridium:` (Google Drive) must be added to `RCLONE_CONFIG_B64` by the user. I did not ask for or handle any credentials.
- Mode A is a standalone executor. It is not yet wired into `engine/loop.py` strategy specs (delta selection needs IV from bars + spot + rate).
- Mode B (hourly bars), Mode E (TCBBO) and the scale steps (5 sessions → month → year) have not been run for long history. The Dec-2025 cbbo path has already been validated for 1, 5 and about 20 days (`docs/databento-adapter.md`).
- The Statistics 2021Q2 and Definitions 2025Q1 quarantines are excluded by default; nothing was read from them.
