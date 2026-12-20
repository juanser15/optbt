# Volcast v3: pre-registration (written 2026-12-20, before any structure P&L is computed)

## Data
- Events: options-detected earnings, 2013-04 to 2021-09, 10,717 events on 1,194 roots (tools/build_eq_events.py).
  Against the yfinance calendar for 70 tickers: precision 0.89, recall 0.79 at the exact day.
- Reads at the d0 close for the first expiry e1 with at least 1 trading day left (tools/build_eq_event_reads.py).
- Marks: daily OPRA bars, median venue close (no bid/ask before 2026). Costs: the 2026 tcbbo half-spread table by root
  and bucket (body, shoulder, wing), with a 75th-percentile fallback for roots that lack one. Costs paid on entry and exit.

## Windows
- Discovery: events 2013-04 to 2018-12. The only window where thresholds are chosen.
- Holdout: 2019-01 to 2021-09. Looked at once.
- Final check: 2025-26 events with real 15:45 quotes from tcbbo, if coverage allows.
- The level ratio |move|/IM was already seen for all years (mean 0.68-0.78 every year). Level tests are therefore
  marked as partly seen; the shape tests below were not looked at.

## Signals (higher value = sell that dimension), each a percentile within its own root's past events, then within the date
1. Level: IM / forecast move, where forecast = median of that root's last 8 realized |move|/IM times IM (needs at least 4 past events).
2. Body vs wings: bf10_n (wings rich if high).
3. Skew: -rr25_n (puts rich if high).
4. Term: term = atm / atm30 (event premium in the front).

## Structures (one per signal, entered d0 close, exited d1 close, size = 1% of NAV premium at risk per event)
1. Level: short ATM straddle, delta-hedged with the forward at entry.
2. Body vs wings: short iron fly minus short 10-delta strangle (wing exposure only).
3. Skew: short 25-delta risk reversal (sell put, buy call), delta-hedged.
4. Term: short front straddle, long the 30-day straddle in vega-neutral size.
Each also tested as the opposite side when the signal is in the bottom quintile.

## Pass criteria
- Top-quintile minus bottom-quintile per-event net return: t >= 2 in discovery and Benjamini-Hochberg <= 10% across the
  4 signals x 2 sides; same sign and t >= 1.5 in the holdout.
- Reported for every test: CAGR, Sharpe, volatility, max drawdown, number of trades.
- Control: the unconditional version of each structure on every event.

## Known gaps
- No historical quotes before 2026: costs are borrowed from 2026 and may understate 2013-2016 spreads.
- Timing is from the crush day; pre-open and after-close reports share the same d0 close entry.
- Detector misses about 21% of events; the misses lean toward names with flat term structures.
