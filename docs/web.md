# Web front

A local page to build a strategy, run it on any chain store, compare runs and open the full report. Nothing leaves the machine.

```bash
pip install fastapi uvicorn          # or: pip install -e .[web]
python -m optbt.cli web --store cboe=store --store databento=/path/to/store_databento
# open http://127.0.0.1:8765
```

- **Data:** pick the store and clock (`daily`, hourly `all`, `1m`), the date range and the account:
  - `options + T-bills` is the stand-alone strategy;
  - `SPY + overlay` is the book held on top of SPY.
  For the `1m` clock, set **Max DTE to load** (e.g. 0 for 0DTE) so only the contracts you trade are loaded.
- **When:**
  - entry monthly (first trading day, 15:30) or every day at a time;
  - expiry: nearest monthly, nearest listed, or closest to a DTE, with a minimum DTE.
- **Legs:** call or put, strike by Δ, K/S or K, and a quantity that is either a fixed number (negative = short) or one shared ratio (`cost-neutral` or `γ-neutral`).
- **Sizing, hedge, exits:**
  - contracts per book;
  - daily delta hedge or none;
  - settlement at the last snapshot or at the official close (use the close for 0DTE);
  - optional exit at +TP × or −SL × the entry credit/debit (checked every snapshot; the book then stays flat until the next entry);
  - costs (spread fraction and $ per contract).
- **Runs:** every run is saved as `runs/web/<name>-vN` and is never overwritten. Tick runs to compare them, **Load into form** to start from a saved spec, and **Open report** to render the versioned HTML report with SPY as the benchmark.

Errors name the field, and the page highlights the input. API: `GET /api/stores`, `POST /api/run`, `GET /api/runs`, `GET /api/runs/{id}`, `GET /api/runs/{id}/ledger`, `POST /api/report`.

## Load data from the page (Replit)

`python -m optbt.cli web --data data` adds a **Load data** card. Pick a ticker, a date range and the clocks; the
job then:

1. downloads 1-minute and daily bars and dividends from Twelve Data, and DTB3 from FRED, into `data/external/<name>/`;
2. reads the Meridium journals, downloads each day's OPRA `definition` and `cbbo-1m` file from the lake on Drive,
   checks size and SHA-256 against the journal (a mismatch deletes the copy and stops), extracts the ticker and
   deletes the raw file;
3. builds the store in `data/stores/<TICKER>-<start>-<end>/` and adds it to the Store list.

The lake is only read. Days that are not in the journals are not loaded (coverage is never assumed).

Secrets (Replit → Tools → Secrets); the page only shows whether each is set:

| Secret | What |
|---|---|
| `RCLONE_CONFIG_B64` | `base64 -w0 ~/.config/rclone/rclone.conf` of a config with a Drive remote named `meridium` |
| `TWELVE_DATA_API_KEY` | Twelve Data key |
| `FRED_API_KEY` | FRED key |
| `MERIDIUM_REMOTE` (optional) | default `meridium:Meridium/Databento/OPRA_lake_03` |
| `MERIDIUM_JOURNALS` (optional) | comma list of journal paths in the lake; found automatically (`state_*.json`, two levels deep) |

Limits: one load at a time, at most 400 calendar days per load. The 1-minute clock is large; load short ranges.

## Two tabs

- **Systematic**: rule-based books with no signal (the form above). Any store works, including the daily-bar stores
  built from the monthly OPRA bars for any optionable root:
  `python tools/build_bar_store_from_month.py --base DATA --root QQQ --market-csv MARKET --out stores/QQQ`
  (`--root SPXW --spot-root SPXD` for SPX weeklies/EOMs; European roots never get early exercise).
- **Signals & RV**: a strategy decides, at each close, the positions it wants across any underlyings and expiries; the
  engine (`optbt/rv/engine.py`) trades the difference at the next close, delta-hedges each underlying and attributes
  P&L by leg tag and hedge. Built-in examples: cross-asset vol RV (A vs B straddles), term-structure RV (front vs back
  straddles), VRP short straddle; `examples/rv/skew_rr-v1.py` is a template for your own.

```bash
python -m optbt.cli web --multi DATA \
    --store SPY=stores/SPY --store QQQ=stores/QQQ --store IWM=stores/IWM --store SPXW=stores/SPXW \
    --rv-plugin examples/rv/skew_rr-v1.py
```

`DATA` holds `month/bars_*.parquet` and `prep/fwd_*.parquet` (tools/build_eq_month.py, tools/build_eq_forwards.py) and
optionally `costs_2026.parquet` (tools/build_eq_costs.py: half-spreads by root from 2026 quotes). Panels are cached in
`DATA/cache` on first use (~30-60 s per name). Runs are saved as `runs/rv/<name>-vN` and never overwritten.

Writing a strategy: subclass `optbt.rv.strategies._Base`, decorate with `@register`, set `key`, `title`, `params`
(name -> (default, help)) and `roots`, and implement `on_close(ctx)` returning a list of `Leg`s (target contracts,
positive long), `None` to keep the current targets or `[]` to go flat. `ctx` offers `chain(root)`, `spot(root)`,
`expiry(root, dte)`, `pick(root, expiry, type, delta=|strike=)`, `straddle(root, dte)`, `atm_iv(root, dte)`, `nav`,
`positions`. Use only `ctx` and your own stored history: the engine fills at the next close, and
`tests/rv/test_engine.py` checks that changing future data never changes past results.
