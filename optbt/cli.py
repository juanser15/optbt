"""python -m optbt.cli run <strategy.py> --out runs/<name>-vN/ [--store store] [--clock daily] [--start] [--end]
python -m optbt.cli report SPEC [SPEC ...] --out reports/<name>-vN.html --title T [--conclusion-file F] [--trades-json F]

The strategy file defines `strategy` (an optbt Strategy) and may define `market_kwargs` (dict for MarketData).
Output directories carry a version suffix and are never overwritten."""
from __future__ import annotations

import argparse
import json
import re
import runpy
import sys
from pathlib import Path

import pandas as pd


def _cmd_run(a) -> int:
    out = Path(a.out)
    if not re.search(r"-v\d+$", out.name.rstrip("/")):
        print(f"output directory must end in -vN (e.g. runs/p10-v1), got {out.name!r}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"{out} exists: pick the next version, runs are never overwritten", file=sys.stderr)
        return 2
    from optbt.data.market import MarketData
    from optbt.data.store import ChainStore
    from optbt.engine.checks import check_run
    from optbt.engine.loop import run
    from optbt.metrics.standard import benchmark, standard

    ns = runpy.run_path(a.strategy)
    if "strategy" not in ns:
        print(f"{a.strategy} must define `strategy`", file=sys.stderr)
        return 2
    store = ChainStore(a.store, clock=a.clock, cache_dir=str(Path(a.store) / "cache"))
    market = MarketData(a.store, clock=a.clock, **ns.get("market_kwargs", {}))
    res = run(ns["strategy"], store, market, start=a.start, end=a.end)
    r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    spy, cash = benchmark(market, r.index)
    hs = res.extra.get("hedge_shares")
    met = standard(r, spy, cash, res.ledger, hedge_shares=hs, stock_costs=float(res.daily.stk_cost.sum()))
    met["violations"] = check_run(res)
    out.mkdir(parents=True)
    res.daily.to_parquet(out / "daily.parquet")
    res.ledger.to_parquet(out / "ledger.parquet")
    res.events.to_parquet(out / "events.parquet")
    meta = dict(res.meta, strategy_file=str(Path(a.strategy).resolve()), qa=res.qa)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "metrics.json").write_text(json.dumps(met, indent=1, default=str))
    print(f"{out}: CAGR {met['cagr']:.2%}  Sharpe {met['sharpe']:.2f}  vol {met['vol']:.2%}  max DD {met['max_dd']:.2%}  "
          f"trades {met['n_option_trades']} options / {met['n_stock_trades']} stock")
    return 0


def _cmd_qa(a) -> int:
    out = Path(a.out)
    if not re.search(r"-v\d+\.json$", out.name):
        print(f"report name must end in -vN.json, got {out.name!r}", file=sys.stderr)
        return 2
    if out.exists():
        print(f"{out} exists: pick the next version, reports are never overwritten", file=sys.stderr)
        return 2
    from optbt.data.market import MarketData
    from optbt.data.qa import chain_qa
    from optbt.data.store import ChainStore
    store = ChainStore(a.store, clock=a.clock)
    market = MarketData(a.store, clock=a.clock)
    q = chain_qa(store, market, store.calendar[::a.every])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(q, indent=1, default=str))
    print(json.dumps(q, indent=1, default=str))
    return 0


def _market_factory(store):
    from optbt.data.market import MarketData
    return MarketData(store, clock="daily")


def _cmd_report(a) -> int:
    from optbt.report.html import render
    from optbt.report.runs import from_accounts, from_overlay_returns, from_run_dir, parse_spec, spy_run
    out = Path(a.out)
    if not re.search(r"-v\d+\.html$", out.name):
        print(f"report name must end in -vN.html, got {out.name!r}", file=sys.stderr)
        return 2
    stem = out.with_suffix("")
    if any(q.exists() for q in (out, Path(f"{stem}-metrics.csv"), Path(f"{stem}-daily.csv"))):
        print(f"{out} exists: pick the next version, reports are never overwritten", file=sys.stderr)
        return 2
    market = _market_factory(a.store)
    trades = json.loads(Path(a.trades_json).read_text()) if a.trades_json else {}
    runs = []
    for spec in a.specs:
        path, col, label = parse_spec(spec)
        if col is None:
            runs.append(from_run_dir(path, market))
            continue
        label = label or col
        side = Path(path).with_name("meta.json")
        meta = json.loads(side.read_text()) if side.exists() else {}
        if "accounts" in Path(path).name:
            runs += from_accounts(path, {col: label}, market, trades, tag=meta.get("tags", {}).get(col, meta.get("tag", "prereg")),
                                  meta={k: meta[k] for k in ("code_version", "data_version") if k in meta})
        else:
            runs += from_overlay_returns(path, {col: label}, market, trades,
                                         tag=meta.get("tags", {}).get(col, meta.get("tag", "export")),
                                         meta={k: meta[k] for k in ("code_version", "data_version") if k in meta})
    days = pd.DatetimeIndex(sorted(set().union(*[set(r.acct.index) for r in runs])))
    spy = spy_run(market, days)
    if not a.no_spy:
        runs.append(spy)
    read = lambda f: Path(f).read_text().strip() if f else ""
    res = render(runs, out, a.title, read(a.conclusion_file), read(a.method_file), spy=spy.acct)
    M = res["metrics"]
    for _, m in M.iterrows():
        print(f"{m['name']}: CAGR {m.cagr:.2%}  Sharpe {m.sharpe:.2f}  vol {m.vol:.2%}  max DD {m.max_dd:.2%}  "
              f"trades {'n/a' if pd.isna(m.trades) else int(m.trades)}")
    print(f"wrote {res['html']}")
    return 0


def _cmd_ingest(a) -> int:
    from optbt.data import sources as src
    from optbt.data.pipeline import ingest_config
    if a.list_sources:
        for kind, names in src.available().items():
            print(f"{kind}: {', '.join(names)}")
        return 0
    for rec in ingest_config(a.config):
        keys = ("date", "clock", "rows", "iv_coverage", "parity_median_abs_bps")
        print(json.dumps({k: rec[k] for k in keys if k in rec}, default=str))
    return 0


def _cmd_web(a) -> int:
    from optbt.web.app import serve
    stores = {}
    for x in a.store or []:
        name, _, path = x.partition("=")
        if not path:
            name, path = Path(x).name, x
        stores[name] = path
    print(f"optbt web on http://{a.host}:{a.port}  stores: {stores}")
    for f in a.rv_plugin:
        runpy.run_path(f)
    serve(stores, a.runs, a.reports, host=a.host, port=a.port, data_dir=a.data, multi=a.multi, rv_runs=a.rv_runs,
          cost_table=a.cost_table, minute=a.minute, market=a.market, hourly=a.hourly, cboe=a.cboe, st_runs=a.st_runs)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="optbt")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one strategy file")
    r.add_argument("strategy")
    r.add_argument("--out", required=True)
    r.add_argument("--store", default="store")
    r.add_argument("--clock", default="daily", choices=["daily", "all"])
    r.add_argument("--start")
    r.add_argument("--end")
    q = sub.add_parser("qa", help="chain data-quality report")
    q.add_argument("--store", default="store")
    q.add_argument("--clock", default="daily", choices=["daily", "all"])
    q.add_argument("--every", type=int, default=20, help="sample every N-th snapshot")
    q.add_argument("--out", required=True)
    rp = sub.add_parser("report", help="HTML + CSV report of one or more runs, side by side")
    rp.add_argument("specs", nargs="+", help="run folder, or FILE.parquet:COLUMN[=Label]")
    rp.add_argument("--out", required=True, help="reports/NAME-vN.html")
    rp.add_argument("--title", required=True)
    rp.add_argument("--conclusion-file")
    rp.add_argument("--method-file")
    rp.add_argument("--trades-json", help="{label: trade count} for panel runs")
    rp.add_argument("--no-spy", action="store_true")
    rp.add_argument("--store", default="store")
    ig = sub.add_parser("ingest", help="build a chain store from any configured sources (YAML)")
    ig.add_argument("--config", help="YAML: underlying, out, clocks, days, chain/spot/rate/dividends")
    ig.add_argument("--list-sources", action="store_true", help="print the registered source names")
    wb = sub.add_parser("web", help="local web front: build, run and compare strategies")
    wb.add_argument("--store", action="append", help="NAME=PATH of a chain store (repeatable)")
    wb.add_argument("--data", help="folder for on-demand loads ('Cargar datos'); stores built there are listed")
    wb.add_argument("--multi", help="folder with month/bars_*.parquet and prep/fwd_*.parquet: enables the Signals & RV tab")
    wb.add_argument("--rv-runs", default="runs/rv")
    wb.add_argument("--rv-plugin", action="append", default=[],
                    help="python file whose strategies use @optbt.rv.strategies.register (repeatable)")
    wb.add_argument("--minute", help="folder built by tools/build_minute_day.py: enables the intraday strategies")
    wb.add_argument("--hourly", help="folder built by tools/build_hour_smiles.py: hourly history since 2013 for Intraday & weekly")
    wb.add_argument("--cboe", help="folder built by tools/build_cboe_hours.py: real hourly bid/ask 2012-2023, SPXW and SPX, for Intraday & weekly")
    wb.add_argument("--st-runs", default="runs/st", help="where Intraday & weekly runs are kept")
    wb.add_argument("--market", help="folder with <ROOT>.csv daily closes, for intraday expiry settlement")
    wb.add_argument("--cost-table", help="half-spread table by root (default <multi>/costs_2026.parquet)")
    wb.add_argument("--runs", default="runs/web")
    wb.add_argument("--reports", default="reports/web")
    wb.add_argument("--host", default="127.0.0.1")
    wb.add_argument("--port", type=int, default=8765)
    a = p.parse_args(argv)
    return {"run": _cmd_run, "qa": _cmd_qa, "report": _cmd_report, "ingest": _cmd_ingest, "web": _cmd_web}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
