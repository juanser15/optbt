# SDD ledger — plan: /home/claude/optbt/docs/superpowers/plans/2026-12-10-optbt-phase2-v1.md
Spec: design v1 (read). Base: 3c4f718 on branch phase2.
Pre-flight: T1 features -> T2 ranks -> T7 study (column names wing_cost/put_skew/call_skew/rel_skew/term); T3 registry -> T7/T8 (preregister before run); T4 sweep uses run() + fast path cache; T5 uses run(); no conflicts.
Task 1: complete — IV columns equal sg_features exactly on 2,877 days; Ruling: rv21 from 15:30 snapshot spots (causal) differs from the study's close-based rv (median 0.8 vol pts, corr 0.98); test asserts that range instead of the plan's 2-pt/95% guess — cost if wrong: none.
Task 2: complete — ranks equal the study's exactly on all four ranked columns.
Task 3: complete — registry tests 4/4.
Task 4: complete — 1,000 static runs in ~10 s on 2 cores (target < 60 s); grid equals individual runs; parallel equals serial.
Task 4: Ruling: static sweeps run in-process (cached unit aggregates beat a pool); path-dependent sweeps use a fork pool (copy-on-write store); the fork-with-threads DeprecationWarning is filtered with the reason in code — cost if wrong: a rare deadlock in a worker on this platform (fall back to n_jobs=1).
Task 5: complete — choices invariant to perturbing data after a window's test start; candidates without 126 fit days excluded.
Task 5: Ruling: candidates are run once over the full period and their causal daily returns are stitched (no switch trades) — cost if wrong: OOS ignores the cost of switching structures between windows.
Task 6: complete — 95% CI covered the true difference in >= 45/50 AR(1) trials; reproducible by seed.
Task 7 (prep): Ruling: added Strategy.leg_rule (structure-by-signal, spec §5.3) — needed to rebuild D2; re-strikes reuse the structure the book was opened with — test_leg_rule RED→GREEN — cost if wrong: none.
Task 7: complete — D1 rebuilt from specs equals the golden on the study's features (1e-9); mutation check (MULT 1.5->1.4) fails the test. Study module tests were written alongside the module (RED not observed for the module itself; sensitivity shown by the mutation check).
Task 7: RESULT (causal features, budget 0.1%/roll, unscaled): D1 ann diff vs D0 +0.05%/yr, 95% CI [-0.06%, +0.17%], p(<=0) 0.22 -> prereg FAILS once the same-day close leak in rv is removed (legacy sum_ret -0.0199 vs causal -0.0237). D2 and D3 fail as before. D2b (posthoc) +0.18%/yr, CI [+0.05%, +0.32%], p 0.005 -> a candidate for a fresh preregistered test on new data.
Task 8 (finding): 2022-07-15 and 2022-08-15 carry no vendor greeks (every IV and delta is 0) although quotes are fine; moneyness picks failed there because eligibility required a delta, and hedges used delta 0. Fixed: moneyness/strike picks ignore greeks; cleaning carries greeks over rows with IV<=0 or delta==0 (tests RED→GREEN). Delta picks on those two days still skip (no IV to rebuild a delta).
Task 8: Ruling: v1 hourly golden rebalance tolerance 2 -> 5 (17101 vs 17105): the study hedged with vendor delta 0 on rows with missing greeks — cost if wrong: none.
Task 8: complete — tests 7/7; preregistered runs recorded as cboe_<IDX>-v1/-v2/-v3 (v1: before the greek-gap fixes; v2: moneyness fix; v3: own-delta fallback). runs/cboe-validation-v1 output dir was deleted locally (its registry entries remain).
Task 8: RESULT v3 (2012-03..2023-08, zero-cost replicas): PUT corr_m 0.977, ann diff -0.17% PASS; PPUT 0.993, +0.36% PASS; BXM 0.976, +1.68% FAIL (ann diff > 1.5%); BXMD 0.987, +1.83% FAIL. Diagnostic (posthoc, not registered): writing the BXM call further OTM widens the gap (1.003 -> +1.80%, 1.006 -> +2.00%), so strike convention is not the cause; open item.
Final review (fresh reviewer, opus): 2 Critical (C1 phantom dividend on ITM calls held over ex-date / inverted flag; C2 registry integrity), 3 Important (I1 walk-forward zeros, I2 code_version ignores untracked, I3 prereg in the same call as the run), 11 Minor. Re-graded: all stand.
Final: fixed C1 (phantom dividend / inverted early-exercise flag) — test_exercise.py 3 tests RED→GREEN, test_loop/test_fastpath updated to assignment semantics, suite 183/183
Final: fixed C2 (registry integrity: closure/global hash, complete once, meta-checked, registry-evaluated criteria, sha chain + verify, tracked file) — test_spec closure/global/determinism tests + test_registry.py RED→GREEN, suite 193/193
Final: fixed I3 (separate prereg step pinning clean code_version, data/market versions, window, close_at_end, clock; runs refuse without pending entries) — test_registry, test_signals_study, test_validation RED→GREEN, suite 193/193
Final: fixed I2 (code_version counts untracked files; scoped to last commit touching optbt/) — test_provenance.py RED→GREEN, suite 193/193
Final: Ruling: code_version is the last commit touching optbt/ rather than HEAD — committing the registry between prereg and run must not change the pinned version; tools/ and docs are outside it (strategies are pinned by config_hash, data by data_version) — cost if wrong: a change in tools/ that alters inputs without changing config_hash/data_version would go unpinned
Final: Ruling: code_version stays cached once per process for the installed package (explicit paths are uncached) — the code a process runs is fixed at import — cost if wrong: a file added mid-process is not reported dirty
Final: Ruling: old runs/registry.jsonl archived unchained at registry/archive/; signals study and CBOE re-runs use new names (-v2 / -v4) — cost if wrong: none to results, v1–v3 entries are not chain-verified
Final: fixed I1 (walk-forward scored flat days as 0) — test_flat_days_are_not_scored + test_in_position_matches_between_engines RED→GREEN, suite 195/195
Final: fixed M1 (negative index in replace_path) — test_replace_path_rejects_negative_index RED→GREEN, suite 199/199
Final: fixed M2 (non-atomic npz cache write) — test_series_cache_write_is_atomic RED→GREEN, suite 199/199
Final: fixed M3 (fast-path and parity caches keyed by id(market)) — test_unit_cache_is_keyed_by_market_content RED→GREEN, suite 199/199
Final: fixed M11 (weak cache-reuse assertion) — test_static_sweep_builds_unit_aggregates_once (test-only hardening, passes on current code), suite 199/199
Final: minor (deferred): M4 rv annualization assumes one snapshot per day; wrong on the 'all' clock (features are built on the daily clock today)
Final: minor (deferred): M5 validation does not report replica/index day mismatches in the summary table (counts are in compare())
Final: minor (deferred): M6 qyield in pricing helpers reads the same-day close
Final: minor (deferred): M7 carried vendor greeks have no QA counter; NaN-delta handling differs between engines on carried rows
Final: minor (deferred): M8 close_at_end=True prices the final exit differently from the legacy studies (documented, the study runs pin it)
Final: minor (deferred): M9 no QA count for snapshots with no chain rows
Final: minor (deferred): M10 ledger cosmetics (cost on expiry rows, stale on exercise rows)
Final: re-run CBOE validation v4 (prereg df02ecf, code e8f76ff): PUT corr_m 0.977 diff -0.17%/yr PASS; BXM 0.978 +0.32% PASS (v3 +1.68 FAIL); BXMD 0.988 +0.78% PASS (v3 +1.83 FAIL); PPUT 0.993 +0.36% PASS
Final: re-run signals study v2 (prereg df02ecf, code e8f76ff): D1 +0.05%/yr CI[-0.06,+0.17] p 0.215 FAIL; D2 +0.03% p 0.351 FAIL; D3 -0.12% p 0.971 FAIL; D2b (posthoc) +0.18% CI[+0.05,+0.32] p 0.005 candidate only — identical to v1 (put-only books are untouched by C1)
