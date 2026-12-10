"""python -m optbt.cli run <strategy.py> --out runs/<name>-vN/ [--store store] [--clock daily] [--start] [--end]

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
    a = p.parse_args(argv)
    return _cmd_run(a) if a.cmd == "run" else _cmd_qa(a)


if __name__ == "__main__":
    sys.exit(main())
