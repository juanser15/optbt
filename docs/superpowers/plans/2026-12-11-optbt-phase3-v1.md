# optbt Phase 3 Implementation Plan: metrics library, HTML/CSV report, comparison mode

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Any set of runs (CLI run folders or study panels) becomes a versioned, interactive HTML report plus CSVs with one command, with N runs side by side.

**Architecture:** A pure metrics library on daily account returns (`optbt/metrics/core.py`). A small `Run` container with loaders for the three output shapes that exist today (`optbt/report/runs.py`). A renderer that turns runs into one self-contained HTML file (Plotly + KaTeX from jsdelivr) and two CSVs (`optbt/report/html.py`). A `report` CLI subcommand. Exit: three reports regenerated from saved runs.

**Tech Stack:** Python 3.13, numpy, pandas, pytest; Plotly.js 2.35.2 and KaTeX 0.16.11 from cdn.jsdelivr.net (no new Python dependencies).

**Spec:** `docs/2026-12-10-options-backtester-design-v1.md` §5.7 (report), §6 phase 3.

## Global Constraints

- Every delivered file carries `-vN` before its extension and is never overwritten: the writer refuses an existing path or a name without `-vN`.
- Every scorecard reports CAGR, Sharpe, vol, max drawdown and number of trades, for every run. A run without a trade count shows "n/a", never a blank.
- Formulas are typeset with KaTeX, never monospace text.
- Charts come before tables. Runs are compared side by side in every chart. Each report ends with a short conclusion paragraph, supplied by the caller.
- Every chart has hover tooltips. Sober look: white background, one accent colour (first run), benchmark in dark grey, other runs from a fixed categorical order, never cycled; more than 8 runs raises.
- External stock data is described as "external stock bars", never by vendor name.
- Sharpe is on excess return over T-bills: mean(acct − cash) / std(acct) × √252, the convention already used in `hmm_surface.account_metrics`.

## Review Focus

1. Runs with different date windows. Each run's metrics use its own window. Charts plot each run from its own start, equity rebased to 1. The scorecard shows each run's start and end. Test: two runs with different starts.
2. Intraday-stamped daily series (CLI `daily.parquet` has a 15:30 stamp, `hmm_surface` panels are midnight). They are summed per calendar day before anything else, as `standard()` does. Test: a snapshot-stamped input gives the same metrics as its daily sum.
3. NaN gaps inside an equity panel (accounts start at different dates within one parquet). Leading NaNs are dropped per column. Interior NaNs raise with the column name, never get filled.
4. A run that never trades or is flat (std 0). Sharpe and Sortino come out NaN and render as "n/a". The HTML JSON must stay valid, with no bare `NaN` tokens. Test: a zero-variance run renders and its JSON parses.
5. Labels with quotes, `<`, `&` or non-ASCII (e.g. "Δ80", "P&L"). They are HTML-escaped in tables and JSON-escaped in the data block. Test: a label `A<b>&"Δ"` round-trips.

---

### Task 1: Metrics library

**Files:**
- Create: `optbt/metrics/core.py`
- Test: `tests/metrics/test_core.py`

**Interfaces:**
- Produces: `to_daily(r: pd.Series) -> pd.Series` (sum per calendar day, index normalized); `equity(acct: pd.Series) -> pd.Series` (cumprod of 1 + r, starts at 1 + r0); `drawdown(eq) -> pd.Series`; `summarize(acct: pd.Series, cash: pd.Series, spy: pd.Series | None = None, trades: int | None = None) -> dict` with keys `start, end, years, cagr, vol, sharpe, sortino, max_dd, max_dd_days, calmar, worst_month, pct_pos_months, beta, corr, trades`; `annual_returns(acct) -> pd.Series` (calendar-year compounded, indexed by int year); `rolling_sharpe(acct, cash, window=252) -> pd.Series`.

- [ ] **Step 1: Write the failing tests**

```python
def test_summarize_constant_growth():
    days = pd.bdate_range("2020-01-01", periods=253)
    acct = pd.Series(0.0004, index=days); cash = pd.Series(0.0001, index=days)
    m = summarize(acct, cash, trades=12)
    assert m["vol"] == 0.0 and np.isnan(m["sharpe"]) and m["max_dd"] == 0.0 and m["trades"] == 12
    assert abs(m["cagr"] - ((1.0004 ** 253) ** (365.25 / (days[-1] - days[0]).days) - 1)) < 1e-12

def test_summarize_known_drawdown_and_sharpe():
    days = pd.bdate_range("2021-01-01", periods=4)
    acct = pd.Series([0.10, -0.20, 0.05, 0.0], index=days); cash = pd.Series(0.0, index=days)
    m = summarize(acct, cash)
    assert abs(m["max_dd"] - (0.8 - 1)) < 1e-12          # peak 1.10, trough 0.88
    ex = acct.to_numpy(); assert abs(m["sharpe"] - ex.mean() / ex.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert m["trades"] is None

def test_to_daily_sums_snapshots():
    s = pd.Series([0.01, 0.02, -0.005], index=pd.to_datetime(["2022-03-01 10:00", "2022-03-01 15:30", "2022-03-02 15:30"]))
    d = to_daily(s); assert list(d.round(12)) == [0.03, -0.005] and (d.index == d.index.normalize()).all()

def test_annual_returns_compound_within_year():
    days = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    a = annual_returns(pd.Series([0.1, 0.1, -0.5], index=days))
    assert abs(a[2020] - 0.21) < 1e-12 and abs(a[2021] + 0.5) < 1e-12
```

Plus `test_max_dd_days` (the longest stretch below a prior peak, in trading days: 3 on a hand series) and `test_beta_corr_vs_spy` (acct = 2 × spy gives beta 2 and corr 1).

- [ ] **Step 2: Run them to see them fail**

Run: `pytest tests/metrics/test_core.py -q`. Expected: FAIL, `ModuleNotFoundError: optbt.metrics.core`.

- [ ] **Step 3: Implement `optbt/metrics/core.py`**

Same conventions as `hmm_surface.account_metrics`. vol = std(acct)·√252. Sharpe = mean(acct − cash)/std(acct)·√252, NaN when std is 0. Sortino uses downside std of excess returns. calmar = cagr/|max_dd|, NaN at 0. Months are compounded calendar months.

- [ ] **Step 4: Run them to see them pass**

Run: `pytest tests/metrics/test_core.py -q`. Expected: PASS.

- [ ] **Step 5: Commit** `feat(metrics): core account metrics library`

### Task 2: Runs and loaders

**Files:**
- Create: `optbt/report/__init__.py`, `optbt/report/runs.py`
- Test: `tests/report/test_runs.py`

**Interfaces:**
- Consumes: `to_daily`, `summarize` (Task 1); `optbt.metrics.standard.benchmark(market, days)`.
- Produces: frozen dataclass `Run(name: str, acct: pd.Series, cash: pd.Series, trades: int | None, tag: str, meta: dict)`. `tag` is one of `prereg`, `posthoc`, `benchmark`, `export`. Loaders:
  - `from_run_dir(path, market) -> Run`: CLI folder. acct = cash + daily overlay `ret` summed per day; trades = `n_option_trades + n_stock_trades` from `metrics.json`; tag from `meta.json` (`posthoc` if absent).
  - `from_accounts(path, columns: dict[str, str], market, trades: dict[str, int] | None = None, tag="prereg") -> list[Run]`: equity panel (`hmm_surface`, `hmm_riskoff`, `hmm_gncollar`). acct = pct_change of the column after dropping leading NaNs. An interior NaN raises `ValueError` naming the column.
  - `from_overlay_returns(path, columns, market, trades=None, tag="export") -> list[Run]`: a returns panel on notional. acct = cash + r.
  - `spy_run(market, days) -> Run`: total-return SPY, tag `benchmark`, trades 1.
  - `parse_spec(spec: str) -> tuple[str, str | None, str | None]` for the CLI: `DIR`, or `FILE.parquet:COLUMN[=Label]`.

- [ ] **Step 1: Write the failing tests.** Use a fake market (a `close_series`, `dividends`, `rate_series` with a constant 3% rate) and tmp-path fixtures:
  - `test_from_run_dir_account_is_cash_plus_overlay`: a 3-day `daily.parquet` with 15:30 stamps and `ret` [0.01, 0, −0.01]; acct equals cash/252 + ret per day; trades = 5 + 2 from `metrics.json`.
  - `test_from_accounts_drops_leading_nan_and_rejects_interior_nan`.
  - `test_label_mapping_and_tag`.
  - `test_parse_spec`, covering `runs/x-v1`, `a.parquet:COL`, `a.parquet:COL=My label`, and a label containing `=`.
- [ ] **Step 2: Run them to see them fail.** Run: `pytest tests/report -q`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement `optbt/report/runs.py`.**
- [ ] **Step 4: Run them to see them pass.** Run: `pytest tests/report -q`. Expected: PASS.
- [ ] **Step 5: Commit** `feat(report): Run container and loaders for CLI runs, account panels and return panels`

### Task 3: HTML and CSV renderer

**Files:**
- Create: `optbt/report/html.py`, `optbt/report/template.html`
- Test: `tests/report/test_html.py`

**Interfaces:**
- Consumes: `Run` (Task 2), `summarize`, `equity`, `drawdown`, `annual_returns`, `rolling_sharpe` (Task 1).
- Produces: `render(runs: list[Run], out: str | Path, title: str, conclusion: str, method: str = "", spy: pd.Series | None = None) -> dict` returning `{"html": Path, "metrics_csv": Path, "daily_csv": Path, "metrics": pd.DataFrame}`. The CSVs are `<stem>-metrics.csv` and `<stem>-daily.csv` next to the HTML. Constants: `PALETTE` (8 fixed colours, `runs[0]` takes the accent, a `benchmark`-tagged run takes dark grey) and `CDN` (pinned Plotly and KaTeX URLs).

Page order:
1. Title and window line.
2. KPI cards for `runs[0]`: CAGR, Sharpe, vol, max DD, trades.
3. Equity chart, rebased, with a log-scale toggle.
4. Drawdown chart.
5. Annual returns as grouped bars.
6. Rolling 1-year Sharpe.
7. Sortable scorecard, every metric for every run, with tag, start and end.
8. Metric definitions in KaTeX: CAGR, vol, Sharpe, Sortino, max DD, Calmar.
9. Method block, `method` text plus each run's tag and provenance keys from `meta`.
10. The conclusion paragraph.

One `<script type="application/json" id="data">` block carries all series. Non-finite values are written as `null`. Daily series are thinned to weekly only beyond 5,000 points.

- [ ] **Step 1: Write the failing tests.**
  - `test_refuses_unversioned_and_existing`: `out="r.html"` raises `ValueError`; a second render to the same `-v1` raises `FileExistsError`.
  - `test_writes_html_and_csvs_with_all_runs`: two runs, the file exists, both names appear, the metrics CSV has 2 rows and the five required columns, and its values equal `summarize` to 1e-12.
  - `test_json_block_is_valid_with_flat_run`: a zero-variance run, then `json.loads` of the data block succeeds and has no `NaN`.
  - `test_labels_are_escaped`: label `A<b>&"Δ"`. No raw `<b>` in the HTML outside the JSON, and the JSON round-trips the label.
  - `test_more_than_eight_runs_raises`.
  - `test_cdn_and_katex_present`.
- [ ] **Step 2: Run them to see them fail.** Run: `pytest tests/report/test_html.py -q`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Use `string.Template` substitution on `template.html`, no Jinja. The JS builds charts from the JSON block. Sorting is vanilla JS on header click. Every Plotly trace carries a `hovertemplate` with the run name, date and value. The look follows `SPY_ATM_wings_30d-v1.html`.
- [ ] **Step 4: Run them to see them pass.** Run: `pytest tests/report -q`. Expected: PASS.
- [ ] **Step 5: Look at it.** Render a two-run sample to `/tmp/sample-v1.html`. Screenshot it with playwright (the `hmm_study/shot.py` pattern). Check that every chart draws, hover works, and nothing clips. Also run the dataviz validator on `PALETTE`: `node <dataviz>/scripts/validate_palette.js "<hex,…>" --mode light`. Fix anything that FAILs.
- [ ] **Step 6: Commit** `feat(report): versioned HTML + CSV report with comparison mode`

### Task 4: `report` CLI

**Files:**
- Modify: `optbt/cli.py` (add the `report` subparser and `_cmd_report`)
- Test: `tests/report/test_cli_report.py`

**Interfaces:**
- Consumes: `parse_spec`, the loaders, `spy_run` (Task 2); `render` (Task 3).
- Produces: `python -m optbt.cli report SPEC [SPEC ...] --out reports/NAME-vN.html --title T [--conclusion-file F] [--method-file F] [--trades-json F] [--no-spy] [--store store]`. Specs that name the same parquet are grouped into one loader call. `--trades-json` maps labels to trade counts for panel runs. SPY is added last as the benchmark unless `--no-spy`.

- [ ] **Step 1: Write the failing test.** `test_cli_report_end_to_end`: a tmp CLI run folder plus a tmp accounts parquet, the fake market injected through a module-level hook `_market_factory`, exit code 0, the HTML and both CSVs present, and a second identical call returning 2.
- [ ] **Step 2: Run it to see it fail.** Run: `pytest tests/report/test_cli_report.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the full suite.** Run: `pytest -q`. Expected: all pass (243 + new).
- [ ] **Step 5: Commit** `feat(cli): report subcommand`

### Task 5: Export the signals study's daily returns

The signals study saved only `results.csv`. Re-running it through the registry is refused by the duplicate guard, and rightly so.

**Files:**
- Create: `tools/export_signals_returns.py`
- Modify: `optbt/research/studies/signals.py` (factor the strategy loop into `daily_returns(store, market, F, rolls, **run_kw) -> pd.DataFrame`; `run_study` calls it, so behaviour doesn't change)
- Test: `tests/research/test_signals_export.py`

**Interfaces:**
- Produces: `runs/signals-returns-v1/returns.parquet` (columns = strategy names, overlay daily returns) and `meta.json` with `tag: "export"`, `source: "signals-study-v2"` and `code_version`.

- [ ] **Step 1: Write the failing test.** `daily_returns` on the small fixture store gives the same per-strategy series that `run_study`'s loop produced before the refactor (compare against a direct `run()` per strategy).
- [ ] **Step 2: Run it to see it fail.**
- [ ] **Step 3: Implement the refactor and the tool.** The tool refuses an existing out dir.
- [ ] **Step 4: Run the tool and check it against the recorded results.** Run: `python tools/export_signals_returns.py --out runs/signals-returns-v1`. Expected: for every strategy, `returns.sum()` equals `sum_ret` in `runs/signals-study-v2/results.csv` within 1e-9. The tool prints the max absolute difference and exits 1 if it's above tolerance.
- [ ] **Step 5: Full suite, then commit** `feat(research): export signals study daily returns (no registry write)`

### Task 6: Phase 3 exit: regenerate reports from runs

**Files:**
- Create: `reports/hmm-surface-v4-report-v1.html`, `reports/hmm-gncollar-v7-report-v1.html`, `reports/signals-study-report-v1.html` (+ CSVs), and `reports/README.md` listing the exact commands.

- [ ] **Step 1: HMM v4.** Runs: `HMM_front_d20:delta_one_cash` (label "HMM: SPY on, T-bills off"), `HMM_4m_d80:options`, `HMM_1m_d35:options`, `CALL_4m_d80`, `LONGSPY_front_d20`. Trades from `summary.csv`. The conclusion is the v2 doc's key result.
- [ ] **Step 2: HMM v7.** Runs: `gnc_always_2m_d20_none-v7`, `gnc_riskoff_2m_d20_none-v7`, `gnc_always_3m_d25_skew-v7`, plus the baseline column. Trades from `summary.csv`.
- [ ] **Step 3: Signals.** Runs: `D0_P10_const_prem` plus the study's prereg strategies from `runs/signals-returns-v1`. Trades from `results.csv`.
- [ ] **Step 4: Check.** For each report, the scorecard CAGR, Sharpe and max DD match the study's own `summary.csv`/`results.csv` within 1e-6 where the conventions coincide. Record any convention difference as a ledger ruling. Screenshot each report and read the screenshot.
- [ ] **Step 5: Commit** `docs: Phase 3 exit — reports regenerated from runs`

## Notes for the executor

- The structures (tail-hedge) study from 2026-12-10 lives in `~/spyth_v3`, outside optbt, and has no run folder. It is out of scope here. The exit uses the HMM and signals studies instead. Ledger this as a ruling.
- Hourly runs: `to_daily` handles them; no other path changes.
