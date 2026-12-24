"""Light local web front for optbt: build a strategy in a form, run it on any configured store, compare runs and
open the full HTML report. Everything runs locally; nothing leaves the machine.

python -m optbt.cli web --store cboe=store --store databento=/path/to/store_databento --port 8765
"""
from __future__ import annotations

import os
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.web.spec import SpecError, strategy_from_dict

STATIC = Path(__file__).parent / "static"


def _f(x):
    """JSON-safe float"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


class Workspace:
    """Configured stores, the store/market cache and the saved runs."""

    def __init__(self, stores: dict[str, str], runs_dir: str, reports_dir: str):
        self.stores = {k: str(v) for k, v in stores.items()}
        self.runs_dir, self.reports_dir = Path(runs_dir), Path(reports_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple, tuple] = {}
        self._mk = {}
        self._lock = threading.Lock()

    # ---- stores -----------------------------------------------------------------------------------------------
    def store_info(self) -> list[dict]:
        from optbt.data.manifest import read_manifests
        out = []
        for name, root in self.stores.items():
            clocks = []
            for part in sorted(Path(root).glob("underlying=*/clock=*")):
                man = read_manifests(part)
                if not man:
                    continue
                und = part.parent.name.split("=", 1)[1]
                clocks.append(dict(underlying=und, clock=part.name.split("=", 1)[1],
                                   first=min(m["first_ts"] for m in man)[:10], last=max(m["last_ts"] for m in man)[:10],
                                   rows=int(sum(m.get("rows", 0) for m in man)),
                                   execution_mode=man[0].get("execution_mode", "C_quotes")))
            out.append(dict(name=name, root=root, clocks=clocks, has_market=(Path(root) / "market").exists()))
        return out

    def _load(self, store: str, clock: str, underlying: str, max_dte: int | None):
        from optbt.data.market import MarketData
        from optbt.data.store import ChainStore
        if store not in self.stores:
            raise SpecError("store", f"unknown store {store!r}; configured: {sorted(self.stores)}")
        key = (store, clock, underlying, max_dte)
        with self._lock:
            if key not in self._cache:
                self._cache.clear()   # one chain in memory at a time: a full history is a few GB
                root = self.stores[store]
                st = ChainStore(root, clock=clock, underlying=underlying, max_dte=max_dte,
                                cache_dir=str(Path(root) / f"cache_{clock}"))
                mk = MarketData(root, clock=clock, underlying=underlying)
                self._cache[key] = (st, mk)
            return self._cache[key]

    def _market(self, store: str, clock: str, underlying: str):
        """closes, dividends and rates only: listing old runs must not load their option chains"""
        from optbt.data.market import MarketData
        if store not in self.stores:
            raise SpecError("store", f"unknown store {store!r}; configured: {sorted(self.stores)}")
        k = (store, clock, underlying)
        if k not in self._mk:
            self._mk[k] = MarketData(self.stores[store], clock=clock, underlying=underlying)
        return self._mk[k]

    # ---- runs -------------------------------------------------------------------------------------------------
    def _new_dir(self, name: str) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "run"
        v = 1
        while (self.runs_dir / f"{slug}-v{v}").exists():
            v += 1
        return self.runs_dir / f"{slug}-v{v}"

    def run(self, req: dict) -> dict:
        from optbt.engine.checks import check_run
        from optbt.engine.loop import run as run_strategy
        from optbt.metrics.standard import benchmark, standard
        spec = req.get("spec") or {}
        strat = strategy_from_dict(spec)
        mode = req.get("mode", "standalone")
        if mode not in ("standalone", "overlay"):
            raise SpecError("mode", "standalone or overlay")
        md = req.get("max_dte")
        md = None if md in (None, "") else int(md)
        st, mk = self._load(req.get("store", ""), req.get("clock", "daily"), strat.underlying, md)
        t0 = time.perf_counter()
        res = run_strategy(strat, st, mk, start=req.get("start") or None, end=req.get("end") or None)
        secs = time.perf_counter() - t0
        nav = None
        if req.get("capital") not in (None, ""):
            from optbt.metrics.nav import nav_account
            nav = nav_account(res, float(req["capital"]), float(req.get("nav_frac") or 1.0), bool(req.get("whole")))
            res.daily["ret_unit"] = res.daily.ret  # per unit of roll-date notional, before NAV sizing
            res.daily["ret"] = nav.ret
        legs = None
        if st.clock == "daily" and len(res.ledger):
            from optbt.metrics.legs import leg_attribution
            legs = leg_attribution(res, st, mk)
        r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
        spy, cash = benchmark(mk, r.index)
        met = standard(r, spy, cash, res.ledger, hedge_shares=res.extra.get("hedge_shares"),
                       stock_costs=float(res.daily.stk_cost.sum()))
        met["violations"] = check_run(res)
        out = self._new_dir(req.get("name") or "run")
        out.mkdir(parents=True)
        res.daily.to_parquet(out / "daily.parquet")
        res.ledger.to_parquet(out / "ledger.parquet")
        if nav is not None:
            nav.attrs = {}
            nav.to_parquet(out / "nav.parquet")
        if legs is not None:
            if nav is not None:  # P&L into a snapshot is earned on the scale held before it
                sc = nav.scale.shift(1).reindex(legs.ts).to_numpy()
                num = [c for c in legs.columns if c not in ("ts", "leg")]
                legs[num] = legs[num].mul(sc, axis=0)
            legs.to_parquet(out / "legs.parquet")
        res.events.to_parquet(out / "events.parquet")
        meta = dict(res.meta, qa=res.qa, spec=spec, request={k: v for k, v in req.items() if k != "spec"},
                    created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), seconds=round(secs, 3),
                    tag="posthoc")
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        (out / "metrics.json").write_text(json.dumps(met, indent=1, default=str))
        return self.summary(out.name)

    def _acct(self, d: Path):
        from optbt.metrics.standard import benchmark
        meta = json.loads((d / "meta.json").read_text())
        req = meta.get("request", {})
        mk = self._market(req.get("store"), req.get("clock", "daily"), meta.get("spec", {}).get("underlying", "SPY"))
        daily = pd.read_parquet(d / "daily.parquet")
        r = daily.ret.groupby(daily.index.normalize()).sum()
        spy, cash = benchmark(mk, r.index)
        acct = (spy + r) if req.get("mode") == "overlay" else (cash + r)
        return acct, spy, cash, meta

    def summary(self, run_id: str) -> dict:
        from optbt.metrics.core import drawdown, equity, summarize
        d = self.runs_dir / run_id
        if not (d / "daily.parquet").exists():
            raise SpecError("run", f"unknown run {run_id!r}")
        met = json.loads((d / "metrics.json").read_text())
        acct, spy, cash, meta = self._acct(d)
        trades = int(met.get("n_option_trades", 0)) + int(met.get("n_stock_trades", 0))
        m = summarize(acct, cash, spy=spy, trades=trades)
        ms = summarize(spy, cash, spy=spy, trades=1)
        eq, es = equity(acct), equity(spy)
        step = max(1, len(eq) // 600)  # keep every point when short (0DTE months), thin long histories
        sel = eq.index[::step].union(eq.index[[-1]])
        ev = pd.read_parquet(d / "events.parquet")
        return dict(id=run_id, name=meta.get("request", {}).get("name") or run_id, mode=meta["request"].get("mode"),
                    store=meta["request"].get("store"), clock=meta["request"].get("clock"),
                    created_at=meta.get("created_at"), seconds=meta.get("seconds"), spec=meta.get("spec"),
                    metrics={k: _f(m[k]) for k in ("cagr", "vol", "sharpe", "sortino", "max_dd", "calmar",
                                                   "worst_month", "beta", "corr")} | {
                        "trades": trades, "start": str(m["start"].date()), "end": str(m["end"].date()),
                        "years": _f(m["years"])},
                    benchmark={k: _f(ms[k]) for k in ("cagr", "vol", "sharpe", "max_dd", "worst_month")},
                    violations=met.get("violations", []),
                    events={str(k): int(v) for k, v in ev.kind.value_counts().items()} if len(ev) else {},
                    series=dict(dates=[str(x.date()) for x in sel], equity=[_f(x) for x in eq.reindex(sel)],
                                drawdown=[_f(x) for x in drawdown(eq).reindex(sel)],
                                spy=[_f(x) for x in es.reindex(sel)]))

    def attribution(self, run_id: str) -> dict:
        """Cumulative option P&L ($, before costs) by leg and by Greek, plus totals per leg x Greek."""
        from optbt.metrics.attribution import BUCKETS
        f = self.runs_dir / run_id / "legs.parquet"
        if not f.exists():
            return dict(available=False)
        a = pd.read_parquet(f)
        g = [*BUCKETS, "residual"]
        by_leg = a.pivot_table(index="ts", columns="leg", values="actual", aggfunc="sum").fillna(0.0).cumsum()
        by_gk = a.groupby("ts")[g].sum().cumsum()
        step = max(1, len(by_gk) // 600)
        sel = by_gk.index[::step].union(by_gk.index[[-1]])
        tot = a.groupby("leg")[["actual", *g]].sum()
        ser = lambda x: {str(c): [_f(v) for v in x[c].reindex(sel)] for c in x.columns}
        return dict(available=True, dates=[str(x.date()) for x in sel], legs=ser(by_leg), greeks=ser(by_gk),
                    table={str(k): {c: _f(v) for c, v in r.items()} for k, r in tot.iterrows()})

    def list_runs(self) -> list[dict]:
        out = []
        for d in sorted(self.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "metrics.json").exists() and (d / "meta.json").exists():
                try:
                    out.append(self.summary(d.name))
                except Exception as e:  # a run whose store is no longer configured still lists, without numbers
                    out.append(dict(id=d.name, name=d.name, error=str(e)))
        return out

    def ledger(self, run_id: str) -> list[dict]:
        L = pd.read_parquet(self.runs_dir / run_id / "ledger.parquet")
        L = L[L.reason != "hedge"] if "reason" in L else L
        return json.loads(L.tail(2000).to_json(orient="records", date_format="iso"))

    def report(self, ids: list[str], title: str) -> str:
        from optbt.metrics.core import summarize
        from optbt.report.html import render
        from optbt.report.runs import Run
        if not ids:
            raise SpecError("ids", "select at least one run")
        runs, spy_ref = [], None
        for rid in ids:
            d = self.runs_dir / rid
            acct, spy, cash, meta = self._acct(d)
            met = json.loads((d / "metrics.json").read_text())
            trades = int(met.get("n_option_trades", 0)) + int(met.get("n_stock_trades", 0))
            label = meta.get("request", {}).get("name") or rid
            if meta.get("request", {}).get("mode") == "overlay":
                label = f"{label} (SPY + overlay)"
            runs.append(Run(label, acct, cash, trades, "posthoc", dict(config_hash=meta.get("config_hash"),
                                                                       data_version=meta.get("data_version"))))
            spy_ref = spy if spy_ref is None else spy_ref
        runs.append(Run("SPY", spy_ref, runs[0].cash.reindex(spy_ref.index).fillna(0.0), 1, "benchmark",
                        {"source": "external stock bars, total return"}))
        ms = [(r.name, summarize(r.acct, r.cash, spy=spy_ref, trades=r.trades)) for r in runs]
        best = max(ms[:-1], key=lambda x: x[1]["sharpe"])
        conclusion = (f"{len(ids)} run(s) against SPY over {ms[0][1]['start'].date()} – {ms[0][1]['end'].date()}. "
                      f"Highest Sharpe: {best[0]} at {best[1]['sharpe']:.2f} (SPY {ms[-1][1]['sharpe']:.2f}), "
                      f"CAGR {best[1]['cagr']:.1%}, max drawdown {best[1]['max_dd']:.1%} "
                      f"(SPY {ms[-1][1]['max_dd']:.1%}), {best[1]['trades']} trades. "
                      "Generated from the web front; results are post-hoc unless the strategy was pre-registered.")
        slug = re.sub(r"[^a-z0-9]+", "-", (title or "report").lower()).strip("-")[:48] or "report"
        v = 1
        while (self.reports_dir / f"{slug}-v{v}.html").exists():
            v += 1
        out = self.reports_dir / f"{slug}-v{v}.html"
        render(runs, out, title or "optbt report", conclusion)
        return out.name


def create_app(ws: Workspace, data=None, rv=None, st=None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="optbt")
    if os.environ.get("OPTBT_PASSWORD"):
        from optbt.web.gate import add_gate
        add_gate(app, os.environ["OPTBT_PASSWORD"])

    @app.exception_handler(SpecError)
    async def _spec_err(_, e: SpecError):
        return JSONResponse(status_code=400, content={"field": e.field, "error": e.msg})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/stores")
    def stores():
        return ws.store_info()

    @app.post("/api/run")
    def run(req: dict):
        try:
            return ws.run(req)
        except SpecError:
            raise
        except (ValueError, KeyError, NotImplementedError, FileNotFoundError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from None

    @app.get("/api/runs/{run_id}/attribution")
    def attribution(run_id: str):
        return ws.attribution(run_id)

    @app.get("/api/runs")
    def runs():
        return ws.list_runs()

    @app.get("/api/runs/{run_id}")
    def one(run_id: str):
        return ws.summary(run_id)

    @app.get("/api/runs/{run_id}/ledger")
    def ledger(run_id: str):
        return ws.ledger(run_id)

    @app.post("/api/report")
    def report(req: dict):
        name = ws.report(list(req.get("ids") or []), req.get("title") or "")
        return {"url": f"/reports/{name}", "file": name}

    if data is not None:
        @app.get("/api/data/status")
        def data_status():
            return data.status()

        @app.post("/api/data/load")
        def data_load(req: dict):
            return data.start(req)

        @app.get("/api/data/jobs/{jid}")
        def data_job(jid: str):
            try:
                return data.job(jid)
            except KeyError:
                raise HTTPException(status_code=404, detail="unknown job") from None

    @app.get("/api/st/info")
    def st_info():
        return {"enabled": False} if st is None else {"enabled": True, **st.info()}

    if st is not None:
        from fastapi.responses import JSONResponse, PlainTextResponse

        from optbt.structures.spec import StructureError

        @app.post("/api/st/run")
        def st_run(req: dict):
            try:
                return st.start(req)
            except StructureError as e:
                return JSONResponse({"error": str(e), "field": e.field}, status_code=400)
            except (ValueError, TypeError) as e:
                return JSONResponse({"error": str(e), "field": None}, status_code=400)

        def _known(f, *a):
            try:
                return f(*a)
            except KeyError:
                raise HTTPException(status_code=404, detail="not found") from None

        @app.get("/api/st/runs/{rid}/report.pdf")
        def st_pdf(rid: str, lang: str = "es", compare: str = ""):
            from fastapi.responses import Response
            b = _known(st.pdf, rid, lang, [c for c in compare.split(",") if c])
            return Response(b, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={Path(rid).name}-{'reporte' if lang == 'es' else 'report'}.pdf"})

        @app.post("/api/st/sweep")
        def st_sweep(req: dict):
            try:
                return st.start_sweep(req)
            except StructureError as e:
                return JSONResponse({"error": str(e), "field": e.field}, status_code=400)
            except (ValueError, TypeError, KeyError) as e:
                return JSONResponse({"error": str(e), "field": None}, status_code=400)

        @app.post("/api/st/portfolio")
        def st_portfolio(req: dict):
            try:
                return st.portfolio(req)
            except StructureError as e:
                return JSONResponse(dict(error=str(e), field=e.field), 400)
            except KeyError as e:
                return JSONResponse(dict(error=f"no run {e}", field="overlays"), 404)

        @app.get("/api/st/plan")
        def st_plan(asof: str = "", account: float = 1e6, size: float = 1.0):
            try:
                return st.plan(asof, account, size)
            except (StructureError, ValueError) as e:
                return JSONResponse(dict(error=str(e), field=getattr(e, "field", "plan")), 400)

        @app.post("/api/st/combo")
        def st_combo(req: dict | None = None):
            try:
                return st.start_combo(*[(req or {}).get(k) for k in ("extra", "ivrv", "split", "hedge", "cap")])
            except StructureError as e:
                return JSONResponse(dict(error=str(e), field=e.field), 400)

        @app.get("/api/st/sweeps")
        def st_sweeps():
            return st.list_sweeps()

        @app.get("/api/st/sweeps/{sid}")
        def st_sweep_one(sid: str):
            return _known(st.get_sweep, sid)

        @app.get("/api/st/sweeps/{sid}/table.csv")
        def st_sweep_csv(sid: str):
            return PlainTextResponse(_known(st.sweep_csv, sid), headers={"Content-Disposition": f"attachment; filename={Path(sid).name}.csv"})

        @app.get("/api/st/jobs/{jid}")
        def st_job(jid: str):
            return _known(st.jobs.__getitem__, jid)

        @app.get("/api/st/runs")
        def st_runs():
            return st.list_runs()

        @app.get("/api/st/runs/{rid}")
        def st_one(rid: str, drop: int = 5):
            return _known(st.result, rid, drop)

        @app.get("/api/st/runs/{rid}/trades.csv")
        def st_csv(rid: str):
            return PlainTextResponse(_known(st.csv, rid), headers={"Content-Disposition": f"attachment; filename={Path(rid).name}-trades.csv"})

    @app.get("/api/rv/info")
    def rv_info():
        if rv is None:
            return {"enabled": False}
        return {"enabled": True, **rv.info()}

    if rv is not None:
        @app.post("/api/rv/run")
        def rv_run(req: dict):
            try:
                return rv.start(req)
            except (ValueError, KeyError, TypeError) as e:
                raise HTTPException(status_code=400, detail=str(e)) from None

        @app.get("/api/rv/jobs/{jid}")
        def rv_job(jid: str):
            try:
                return rv.job(jid)
            except KeyError:
                raise HTTPException(status_code=404, detail="unknown job") from None

        @app.get("/api/rv/runs")
        def rv_runs():
            return rv.list_runs()

        @app.get("/api/rv/runs/{run_id}")
        def rv_one(run_id: str):
            try:
                return rv.result(run_id)
            except KeyError:
                raise HTTPException(status_code=404, detail="unknown run") from None

    app.mount("/reports", StaticFiles(directory=str(ws.reports_dir)), name="reports")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


def serve(stores: dict[str, str], runs_dir: str, reports_dir: str, host: str = "127.0.0.1", port: int = 8765,
          data_dir: str | None = None, multi: str | None = None, rv_runs: str = "runs/rv", hourly: str | None = None, cboe: str | None = None, st_runs: str = "runs/st",
          cost_table: str | None = None, minute: str | None = None, market: str | None = None):
    import uvicorn

    from optbt.web.data_jobs import DataLoader
    ws = Workspace(stores, runs_dir, reports_dir)
    dl = DataLoader(ws, data_dir) if data_dir else None
    rv = None
    if multi:
        from optbt.web.rv_api import RVWorkspace
        rv = RVWorkspace(multi, rv_runs, cost_table or str(Path(multi) / "costs_2026.parquet"), minute, market)
    st = None
    if minute or hourly or cboe:
        from optbt.web.struct_api import StructWorkspace
        st = StructWorkspace(st_runs, market or str(Path(minute or hourly or cboe).parent / "market"), minute, hourly, cboe)
    uvicorn.run(create_app(ws, dl, rv, st), host=host, port=port, log_level="warning")
