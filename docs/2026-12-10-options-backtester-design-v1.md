# optbt — Options Backtester · Design v1

*2026-12-10 · status: draft for approval*

## 1. Intent

This is a personal research engine for option strategies. It runs on the CBOE and Databento data we already hold. Today every study (tail hedges, ratio sweeps, structures, vol signals) is a set of one-off scripts. The goal is to describe a strategy in a few lines, run it in seconds, and trust the number: no look-ahead, honest costs, the same answer every time.

**User:** one, for own research. No multi-user, permissions or hosted service.

## 2. Goals, non-goals, anti-goals

**Goals**
- Any listed-option strategy on one underlying:
  - Legs picked by delta, moneyness or strike, on any tenor rule.
  - Sizing by contracts, premium, vega or budget.
  - Rolls, exits and triggers, including re-strike.
  - Delta hedging none, daily or intraday.
- Signals from the vol surface (levels, skew, term structure, ranks) feeding any decision.
- Standard metrics (CAGR, Sharpe, vol, max DD, number of trades) plus the tail-hedge set and Sepp-style regime betas, side by side for many runs.
- Sweeps and walk-forward. Every run is tagged as either *set before testing* or *found after*.
- Interactive HTML report (KaTeX formulas, charts first) and CSV.
- Speed:
  - Single 11-year daily run in under 0.1 s once the chain is cached.
  - 1,000-run sweep in minutes.

**Non-goals (for now)**
- Live trading or broker connectivity.
- Queue-level fill simulation and market impact.
- Exotic pricing.
- Multi-underlying portfolios. Planned later; the design must not block them.

**Anti-goals (fails even if it "works")**
- A result that can't be rerun exactly: data version, config and code hash must be recorded.
- Any decision that can see data after its timestamp.
- Costs that flatter: mid fills by default, or silently dropped trades.
- Missing data filled with synthetic values without flagging it.
- Simple ideas needing boilerplate. A static structure must be about 10 lines.

## 3. Constraints

- **Data, no new paid requests:**
  - CBOE lake on OneDrive: SPY 2012-03 → 2023-08 (gap 2023-08 → 2024-03).
  - Databento OPRA for single names (AVGO and others).
  - Local today:
    - wide SPY chain (all strikes, monthly and roll expiries ≤ 135 DTE, 15:30 snapshot), 98 MB;
    - raw yearly SPY files with all snapshots for 2012–2020 and 2023, 1.5 GB;
    - 2021–22 intraday only for previously extracted contracts.
- **Market inputs:** spot from the chain (parity fill where missing), 3M T-bill, SPY dividends.
- **Stack:** Python 3.11+, numpy/pandas, DuckDB, numba, Plotly. Reports and CSVs carry a version in the filename (`-vN`).

## 4. Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | Package tonight's validated code as a library: a day-by-day lifecycle loop, cached per-contract arrays, rule blocks plus custom Python hooks | Flexible for path-dependent rules; fast enough after array/numba work | **Picked** |
| B | Fully vectorized (strategy = weighted sum of contract series) | Thousands of runs/s, but cannot express re-strike, keep-if-inverted, signal budgets | Kept as a **fast path** inside A for static strategies |
| C | Adapt LEAN / optopsy / backtrader | Heavy (LEAN) or can't express our triggers and tail metrics | Rejected |

## 5. Design

### 5.1 Package layout
```
optbt/
  data/      store.py (partitioned parquet + DuckDB), adapters/{cboe,databento}.py,
             clean.py, calendar.py, market.py (rates, divs, spot)
  spec/      strategy.py (dataclasses), rules.py (built-in blocks)
  engine/    state.py, loop.py (event loop), fastpath.py (vectorized), hedge.py, costs.py
  pricing/   bs.py, greeks.py, minvar_delta.py, stress.py (scenario repricing)
  signals/   surface.py (ATM, fixed-delta IVs, skew, term), ranks.py
  metrics/   standard.py, tail.py, regime.py (Sepp), portfolio.py (equal-DD / equal-episode tests)
  research/  sweep.py, walkforward.py, bootstrap.py, registry.py (prereg log)
  report/    html.py (Plotly + KaTeX template), csv.py
  tests/     golden/, invariants/, lookahead/
```

### 5.2 Data contract (canonical chain)

Partitioned parquet: `underlying=/year=`. One row per (ts, expiry, type, strike).

| Group | Fields |
|---|---|
| Keys | `ts` (exchange time), `underlying`, `expiry`, `type`, `strike`, `root` |
| Quotes | `bid`, `ask` |
| Vendor analytics | `iv`, `delta`, `gamma`, `vega`, `theta`, `oi` (as published) |
| Spot | `spot_bid`, `spot_ask` |

Rules:
- A **manifest** per partition records source file, sha256, row count, snapshot times and adapter version.
- A **data version id** is the hash of the manifests used by a run.
- **Cleaning** runs once at ingest and is recorded:
  - A stub quote is bid ≈ 0 against a blown-out ask, judged against the median of two-sided spreads only. It is marked invalid.
  - Invalid or missing quotes are forward-filled with a `stale_days` counter.
  - Positions carry a configurable max staleness before the run is flagged.
- **Adapters** map vendor layouts (CBOE CSV/parquet, Databento OPRA) into this contract. Single-name data from Databento has no vendor greeks; those are computed in `pricing/`.

### 5.3 Strategy spec (Python, declarative first)
```python
Strategy(
  underlying="SPY", schedule=Monthly(day="first_trading", time="15:30"),
  legs=[Leg("P", delta=-0.10, qty=1), Leg("C", delta=0.10, qty=1)],
  tenor=TargetDTE(91),                      # or NearestMonthly(min_dte=35), or rule(fn)
  sizing=Premium(frac=0.001),               # Contracts | Premium | Vega | Budget
  rules=[DeltaTrigger(add=0.25, restrike=True), GainTrigger(mult=4)],
  hedge=Hedge(mode="none"),                 # none | daily | intraday; delta=chain|bs|minvar
  costs=Costs(spread_frac=0.25, per_contract=0.65, stock_bps=None, stock_per_share=0.0035),
  signals={"wing": WingCost(), "term": TermRatio()},   # available to any rule or hook
  hooks={"on_roll": my_fn},                  # escape hatch for custom logic
)
```
Built-in blocks cover everything used tonight: delta/moneyness/strike pick; tenor rules; four sizing modes; delta, gain, vol and signal triggers; keep-if; budget-by-signal; structure-by-signal; scanner pick.

### 5.4 Engine semantics (the rules that make results trustworthy)

- **Timing:**
  - Decisions at snapshot *t* use data with timestamp ≤ *t* only. Signals use ranks over trailing windows.
  - Trades fill at mid ± `spread_frac` × spread at *t*. Positions mark at mid.
  - Daily P&L is mark-to-mark plus stock-hedge P&L (dividends, financing at the T-bill rate) minus costs.
- **Expiry:** positions held to expiry settle at intrinsic value against the spot of the last snapshot. Early exercise is not modeled. The run is flagged when a short ITM call is held over an ex-dividend date or a short deep ITM put is held near expiry.
- **Roll boundaries:** exit and entry happen on the same snapshot. Delta and hedge targets use the new position.
- **Sizing normalization** is a post-processing utility (for example, equal calm-period budget). It never changes timing.
- **Run output object:**
  - ledger (every trade, with price, spread and cost);
  - daily P&L components;
  - positions and greeks over time;
  - events (rolls, triggers, re-strikes);
  - data-QA summary (stale/stub counts, spot fills, staleness breaches);
  - config, data version, code hash.
- **Fast path:** if a strategy has no path-dependent rules (static legs, fixed sizing, hold to roll), the engine builds it as a weighted sum of cached per-contract series. On overlapping cases this must give identical results to the loop.

### 5.5 Metrics

| Group | Metrics |
|---|---|
| Standard | CAGR, vol, Sharpe, Sortino, max DD and duration, trades (options and stock), turnover, costs paid |
| Tail-hedge | calm carry; payoff, offset and timing per episode; give-back and capture; years of cost repaid; break-even frequency; hit rate; worst-day offset; losing streak; worst 12 m |
| Regime (Sepp) | β_bear / β_normal / β_bull on 16/84% quantiles; marginal bear beta; risk-premia alpha; quadratic convexity |
| Portfolio | SPY + strategy vs SPY + cash at equal max DD and at equal average episode loss |
| Attribution | Taylor: delta, gamma, vega, theta, vanna, volga, residual |

Episodes default to SPY drawdowns below −10%. The episode set is configurable.

### 5.6 Research tooling
- **Sweep:** cartesian or random grid, parallel across cores, results table plus a run registry.
- **Walk-forward:** rolling fit/test windows for any parameter chosen by data.
- **Bootstrap:** block bootstrap of daily P&L for confidence intervals on metric differences.
- **Registry:** each run is tagged `prereg` or `posthoc`. Reports show the tag.

### 5.7 Report
- HTML in the style of tonight's reports: KPI cards, sortable scorecard, interactive Plotly charts with hover, KaTeX definitions, method section, a closing conclusion block.
- A comparison mode puts N runs side by side.
- CSV of all metrics and the daily series.

### 5.8 Performance plan
- Per-contract cleaned series are cached as numpy arrays on disk, keyed by data version.
- The day loop runs on integer indices. The hot path is compiled with numba.
- Chain lookups for strike selection use per-day sorted arrays (expiry, type, delta) and binary search.
- Sweeps run in parallel with process pools.

**Targets (11-year SPY daily)**

| Workload | Target |
|---|---|
| Static fast path | ≤ 0.01 s per run |
| Path-dependent run | ≤ 0.1 s |
| 1,000-run sweep | < 5 min on 8 cores |
| Hourly hedging | ≤ 1 s per run |

### 5.9 Tests (a phase is not done until these pass)

**Golden** (tonight's results, frozen):

| Case | Tolerance |
|---|---|
| v1 1:1 strangle, none/daily/hourly | Identical P&L |
| P10 leg | Cumulative P&L within 0.2% |
| Zero-cost structure | Within 1 pt |
| Ratio sweep 3P:2C | Exact |
| Structures-study P10 hold Covid payoff | Exact |
| D1 signal rule | Exact |

**Invariants:** P&L = Σ attribution + residual (residual bounded); costs ≥ 0; no trade on a missing quote; fast path equals loop where both apply.

**Look-ahead test:** shuffle or perturb all data after date *t* and check that every decision and every P&L up to *t* is unchanged.

**Data-QA tests:** put-call parity residuals, monotone call prices in strike, no negative time value beyond tolerance.

## 6. Phases and exit criteria

| Phase | Scope | Done when |
|---|---|---|
| 0 | Data contract, adapters for the CBOE wide and raw files, manifests, cleaning | SPY 2012–23 ingested with manifests; data-QA report produced |
| 1 | Engine core (loop, costs, hedge, expiry), spec and rule blocks, fast path | All golden tests and invariants pass; look-ahead test passes |
| 2 | Signals, sweeps, registry, walk-forward, bootstrap | The signals study rebuilt from specs; sweep target met |
| 3 | Metrics library and HTML/CSV report and comparison mode | Structures and signals reports regenerated from runs |
| 4 | (Optional) local web page: strategy form, run, compare | Only if you want it after Phase 3 |
| 5 | Data expansion: Databento OPRA adapter, single names, intraday for any held contract, post-2023 SPY | One single-name study and one intraday-hedged study run end-to-end |

## 7. Calls I made (check these)
- Python-first spec with built-in blocks plus hooks. No YAML language until it's needed.
- Daily 15:30 snapshot is the default clock. Intraday is enabled per run when the data exists.
- No early-exercise model; flag the risky cases instead.
- Fills at mid ± ¼ spread plus $0.65 a contract by default, matching tonight's studies.
- Vendor greeks for selection and hedging by default. Own Black-Scholes/min-variance delta as options. Own greeks required for Databento names.
- Normalization (equal budget) lives in post-processing so it can never leak into timing.

## 8. Left to the builder
Internal class shapes, numba kernel boundaries, cache file format, and the HTML template reuse.
