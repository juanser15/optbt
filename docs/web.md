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
