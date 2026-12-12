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
