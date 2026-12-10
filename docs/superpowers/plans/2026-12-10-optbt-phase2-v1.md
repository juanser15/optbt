# optbt Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Causal vol-surface signals, a run registry (set before testing vs found after), sweeps, walk-forward, block bootstrap, the signals study rebuilt from specs, and an external check of the engine against CBOE strategy indexes.

**Architecture:** `optbt/signals` builds one feature row per clock snapshot from the chain store and MarketData (stamped with the snapshot time, so the engine reads it at that snapshot only). `optbt/research` holds the registry, sweep, walk-forward, bootstrap and the two studies (signals rebuild, CBOE index validation). Static strategies in sweeps reuse the fast path's cached unit aggregates.

**Tech Stack:** Python 3.13, numpy, pandas, duckdb, numba, concurrent.futures, pytest.

**Spec:** `docs/2026-12-10-options-backtester-design-v1.md` (§5.6 research tooling, Phase 2 row of §6). Phase 1 ledger: `docs/superpowers/2026-12-10-optbt-phase0-1-ledger-v1.md`.

## Global Constraints
- Phase 1 constraints hold (15:30 clock, costs, no look-ahead, provenance, tests offline).
- A signal row is stamped with the snapshot time it was computed from and uses only data at or before it. Realized vol uses the snapshot spot series, never the 16:00 close of the same day.
- Every study run is recorded in the registry as `prereg` (hypothesis and pass criteria written before the run) or `posthoc`.
- External index data is downloaded once into `store/external/` (never in tests); tests skip when it is absent.
- Thresholds are stated as ranges where they are judgement calls.

## Review Focus
1. Feature day with no 91-DTE bracket (only shorter expiries) → feature NaN, no extrapolation beyond the nearest expiry. Test in Task 1.
2. Rank window with fewer than 252 finite values → NaN rank, tercile defaults to the middle bucket. Test in Task 2.
3. Completing a prereg entry with a strategy whose config_hash differs from the registered one → error. Test in Task 3.
4. Walk-forward window whose fit period lacks data for a candidate → the candidate is excluded, not scored 0. Test in Task 5.
5. CBOE index days missing from the replica (or vice versa) → compared on the intersection only, count reported. Test in Task 8.

---

### Task 1: Surface features
**Files:** Create `optbt/signals/__init__.py`, `optbt/signals/surface.py`; Test `tests/signals/test_surface.py`
**Interfaces:** `surface_features(store: ChainStore, market: MarketData) -> pd.DataFrame` indexed by snapshot ts, columns `atm1m, atm3m, p10, p25, c10, rv21, wing_cost, put_skew, call_skew, rel_skew, term`.
- Per (snapshot, expiry) with DTE >= 5: vendor IV at the strike whose delta is nearest -0.5/+0.5 (ATM = mean), -0.10, -0.25 (puts), +0.10 (calls); rows with bid > 0, ask >= bid, IV > 0.01, delta != 0.
- 30/91-day ATM by total-variance interpolation; p10/p25/c10 at 91 days linear in vol; flat beyond the bracket's nearer side only when one side exists (legacy rule); NaN when no expiry >= target.
- rv21 = std of the last 21 log returns of the snapshot spot series x sqrt(252); wing_cost = p10 - rv21; put_skew = p10 - atm3m; call_skew = c10 - atm3m; rel_skew = p10 / atm3m; term = atm1m / atm3m.
- [ ] Tests: IV columns equal `sg_features.parquet` on every common day (atol 1e-12); rv21 changes on no row <= t when spot after t is perturbed; rv21 within 2 vol points of the close-based legacy value on >= 95% of days.
- [ ] Implement, pass, commit `feat(signals): causal surface features`.

### Task 2: Trailing ranks and terciles
**Files:** Create `optbt/signals/ranks.py`; Test `tests/signals/test_ranks.py`
**Interfaces:** `trailing_rank(s: pd.Series, n=504, min_n=252) -> pd.Series` (share of the previous n finite values strictly below the current one); `tercile(r) -> int` (0 below 1/3, 2 above 2/3, else 1; NaN -> 1).
- [ ] Tests: equals legacy `prank` on all four ranked columns (exact); fewer than 252 values -> NaN; tercile(NaN) == 1.
- [ ] Implement (numpy sliding window), pass, commit `feat(signals): trailing ranks`.

### Task 3: Run registry
**Files:** Create `optbt/research/__init__.py`, `optbt/research/registry.py`; Test `tests/research/test_registry.py`
**Interfaces:** `Registry(path)`; `.preregister(name, strategy, hypothesis: str, criteria: dict) -> dict`; `.complete(name, strategy, result, metrics) -> dict`; `.posthoc(name, strategy, result, metrics, note) -> dict`; `.table() -> pd.DataFrame`. JSONL, append-only; entries carry tag, created_at, config_hash, data/market/code versions.
- [ ] Tests: prereg then complete works; complete without prereg raises; config_hash mismatch raises; a name cannot be preregistered twice; posthoc entries are tagged posthoc.
- [ ] Implement, pass, commit `feat(research): run registry`.

### Task 4: Sweep
**Files:** Create `optbt/research/sweep.py`; Test `tests/research/test_sweep.py`
**Interfaces:** `sweep(base: Strategy, grid: dict[str, list], store, market, n_jobs=1, sample: int | None = None, seed=0, **run_kw) -> pd.DataFrame`. Grid keys are dotted paths into the spec (`legs.2.qty`, `hedge.mode`, `rules.0.add`); one row per run with params, metrics (CAGR, Sharpe, vol, max DD, trades, costs) and config_hash.
- [ ] Tests: a 2x2 grid equals four individual runs; static grids reuse unit aggregates; 1,000 static runs finish in < 60 s on this machine (spec: < 5 min on 8 cores).
- [ ] Implement (fork process pool for path-dependent runs), pass, commit `feat(research): parameter sweep`.

### Task 5: Walk-forward
**Files:** Create `optbt/research/walkforward.py`; Test `tests/research/test_walkforward.py`
**Interfaces:** `walk_forward(candidates: dict[str, Strategy], store, market, fit_years=3, test_years=1, metric="sharpe", start=None) -> WalkForward` with `.choices` (window, chosen, fit metric per candidate) and `.oos` (stitched out-of-sample daily returns).
- [ ] Tests: choice for a window is unchanged when data after its test start is perturbed; a candidate with no fit data is excluded; stitched OOS covers the test windows without overlap.
- [ ] Implement, pass, commit `feat(research): walk-forward`.

### Task 6: Block bootstrap
**Files:** Create `optbt/research/bootstrap.py`; Test `tests/research/test_bootstrap.py`
**Interfaces:** `block_bootstrap_diff(a: pd.Series, b: pd.Series, stat, block=21, n=2000, seed=0) -> dict(point, lo, hi, p_le_0)` on paired days (circular moving blocks).
- [ ] Tests: reproducible with a seed; the 95% CI covers a known mean difference on synthetic AR data in >= 90% of 50 trials; identical series give a degenerate CI at 0.
- [ ] Implement, pass, commit `feat(research): block bootstrap`.

### Task 7: Signals study rebuilt from specs (Phase 2 exit)
**Files:** Create `optbt/research/studies/signals.py`; Test `tests/research/test_signals_study.py`
**Interfaces:** `strategies(features) -> dict[str, Strategy]` for S_P10_delta, D0_P10_const_prem, D1_size, D2b_rel_skew, D3_term; `run_study(store, market, registry) -> pd.DataFrame` (metrics side by side, bootstrap CI of each Dx minus D0 on daily returns).
- [ ] Tests: with legacy features stamped at the snapshot the rebuilt D1 equals the golden (1e-9); with causal features the run completes, is preregistered, and the D1 difference vs legacy is reported; check_run clean for all.
- [ ] Implement, pass, commit `feat(research): signals study from specs`.

### Task 8: CBOE strategy-index validation
**Files:** Create `tools/fetch_cboe_indices.py`, `optbt/research/validation.py`; Test `tests/research/test_validation.py`
**Interfaces:** `monthly_expiry_rolls(store, start=None, end=None) -> RollDates` (roll on each standard monthly expiry's last snapshot into the next monthly); `replicate(name, store, market) -> pd.Series` daily replica returns for PUT (short ATM put, T-bill collateral), BXM (SPY total return + short ATM call), BXMD (SPY + short 30-delta call), PPUT (SPY + long 5% OTM put); `compare(replica, index) -> dict(corr_daily, corr_monthly, ann_ret_diff, te_ann, n_common, n_only_replica, n_only_index)`.
- [ ] Preregister in the registry before running: monthly-return correlation >= 0.95 for PUT and BXM, >= 0.90 for BXMD and PPUT; annual return difference within ±1.5% a year (SPY vs SPX, 15:30 vs the index's 11:30–12:00 roll, American vs European, $1 vs $5 strikes).
- [ ] Tests: compare() on the intersection with counts; replicas run clean (check_run); thresholds evaluated and recorded (pass or fail, both are results).
- [ ] Implement, run, commit `feat(research): CBOE index validation`.
