"""Backend of the 'Signals & RV' tab: list strategies and roots, run a strategy in a background job, keep versioned runs.

Runs are saved as <runs>/<name>-vN/{spec.json, summary.json, daily.parquet, tags.parquet, trades.parquet} and never
overwritten.
"""
from __future__ import annotations

import json
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import pandas as pd


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (pd.Timestamp,)):
            out[k] = str(v.date())
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            out[k] = _f(v)
        else:
            out[k] = v
    return out


class RVWorkspace:
    def __init__(self, base: str, runs_dir: str, cost_table: str | None = None, minute: str | None = None,
                 market: str | None = None):
        from optbt.rv.store import MultiStore
        self.store = MultiStore(base, market=market)
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.cost_table = cost_table if cost_table and Path(cost_table).exists() else None
        self.minute = None
        if minute:
            from optbt.intraday.data import MinuteStore
            self.minute = MinuteStore(minute, market or str(Path(minute).parent / "market"))
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ---- catalog ---------------------------------------------------------------------------------------------
    def info(self) -> dict:
        from optbt.rv.strategies import describe
        st, intr = describe(), None
        if self.minute is not None:
            from optbt.intraday.strategies import describe as d2
            rs = self.minute.roots()
            if rs:
                dd = {r: self.minute.days(r) for r in rs}
                intr = dict(roots=rs, sessions={r: len(v) for r, v in dd.items()}, first=str(min(v[0] for v in dd.values()).date()),
                            last=str(max(v[-1] for v in dd.values()).date()))
                st = st + d2()
        return dict(strategies=st, intraday=intr, roots=self.store.roots(300), coverage=self.store.coverage(),
                    cost_table=bool(self.cost_table))

    # ---- runs ------------------------------------------------------------------------------------------------
    def start(self, req: dict) -> dict:
        from optbt.rv.strategies import make
        from optbt.intraday import strategies as intra
        key, params = req.get("strategy", ""), dict(req.get("params") or {})
        if key in intra.REGISTRY:
            if self.minute is None:
                raise ValueError("no minute data configured (--minute)")
            strat = intra.make(key, params)
            if strat.root not in self.minute.roots():
                raise ValueError(f"no minute data for {strat.root}; available: {self.minute.roots()}")
        else:
            strat = make(key, params)  # validates now, fails fast
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = dict(id=jid, status="running", stage="loading data", started=time.time())
        threading.Thread(target=self._work, args=(jid, req, strat), daemon=True).start()
        return self.jobs[jid]

    def job(self, jid: str) -> dict:
        return self.jobs[jid]

    def _work(self, jid, req, strat):
        from optbt.rv.engine import CostModel, run
        j = self.jobs[jid]
        try:
            if strat.kind == "intraday":
                return self._work_intraday(j, req, strat)
            with self._lock:
                panels = {}
                self.store.release(strat.roots)
                for r in strat.roots:
                    j["stage"] = f"loading {r} (first load builds the panel, about a minute per name)"
                    panels[r] = self.store.panel(r, getattr(strat, 'max_td', None))
            c = req.get("costs") or {}
            scale = float(c.get("scale", 1.0))
            kw = dict(commission=float(c.get("commission", 0.65)), hedge_bp=float(c.get("hedge_bp", 1.0)))
            if c.get("model", "table") == "table" and self.cost_table:
                costs = CostModel.from_table(self.cost_table, scale=scale, **kw)
            else:
                costs = CostModel(body=float(c.get("body", 0.02)) * scale, shoulder=float(c.get("shoulder", 0.04)) * scale,
                                  wing=float(c.get("wing", 0.08)) * scale, **kw)
            j["stage"] = "running"
            res = run(strat, panels, start=req.get("start") or None, end=req.get("end") or None,
                      nav0=float(req.get("nav", 1e6)), costs=costs, hedge=bool(req.get("hedge", True)))
            d = self._new_dir(req.get("name") or strat.key)
            spec = dict(strategy=strat.key, params=strat.p, roots=strat.roots, start=req.get("start"),
                        end=req.get("end"), nav=float(req.get("nav", 1e6)), hedge=bool(req.get("hedge", True)),
                        costs=dict(model="table" if costs.per_root else "flat", scale=scale, **kw,
                                   body=costs.body, shoulder=costs.shoulder, wing=costs.wing),
                        data="OPRA ohlcv-1d daily trade bars (median venue close), parity forwards; decide t close, "
                             "fill t+1 close", created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            (d / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
            (d / "summary.json").write_text(json.dumps(dict(_jsonable(res.summary), notes=res.notes[:50]), indent=1))
            res.daily.to_parquet(d / "daily.parquet")
            res.tags.to_parquet(d / "tags.parquet")
            if len(res.trades):
                res.trades.to_parquet(d / "trades.parquet")
            j.update(status="done", stage="done", run_id=d.name)
        except Exception as e:  # reported to the page
            j.update(status="error", stage="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])

    def _work_intraday(self, j, req, strat) -> None:
        from optbt.intraday.engine import Exec, run_intraday
        x = req.get("exec") or {}
        ex = Exec(latency=int(x.get("latency", 1)), size_frac=float(x.get("size_frac", 1.0)), slippage=float(x.get("slippage", 0.0)),
                  commission=float((req.get("costs") or {}).get("commission", 0.65)),
                  hedge_bp=float(x.get("hedge_bp", 0.25)))
        if ex.latency < 1:
            raise ValueError("latency must be at least 1 minute (a fill on the decision's own quote would look ahead)")
        res = run_intraday(strat, self.minute, req.get("start") or None, req.get("end") or None, float(req.get("nav", 1e6)), ex,
                           progress=lambda k, n: j.update(stage=f"session {k} of {n}"))
        d = self._new_dir(req.get("name") or strat.key)
        spec = dict(strategy=strat.key, kind="intraday", params=strat.p, roots=strat.roots, start=req.get("start"), end=req.get("end"),
                    nav=float(req.get("nav", 1e6)), exec=ex.__dict__,
                    data="OPRA cbbo-1m consolidated quotes; decide at minute t, fill at t+latency at the bid or ask; flat every night",
                    created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        (d / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
        (d / "summary.json").write_text(json.dumps(dict(_jsonable(res.summary), notes=res.notes[:50]), indent=1))
        res.daily.to_parquet(d / "daily.parquet")
        res.daily[["pnl_options", "cost_options", "pnl_hedge", "cost_hedge"]].assign(
            cost_options=-res.daily.cost_options, cost_hedge=-res.daily.cost_hedge).rename(columns={
                "pnl_options": "options at mid", "cost_options": "option spread + fees", "pnl_hedge": "hedge",
                "cost_hedge": "hedge costs"}).to_parquet(d / "tags.parquet")
        t = res.trades.rename(columns={"m": "minute"})
        if len(t):
            t = t.assign(root=strat.root, tag=(pd.Timestamp("2000-01-01 09:30") + pd.to_timedelta(t.minute, unit="min")).dt.strftime("%H:%M"))
            t.to_parquet(d / "trades.parquet")
        j.update(status="done", stage="done", run_id=d.name)

    def _new_dir(self, name: str) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "run"
        v = 1
        while (self.runs_dir / f"{slug}-v{v}").exists():
            v += 1
        d = self.runs_dir / f"{slug}-v{v}"
        d.mkdir(parents=True)
        return d

    def list_runs(self) -> list[dict]:
        out = []
        for d in sorted(self.runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                sp = json.loads((d / "spec.json").read_text())
                out.append(dict(id=d.name, strategy=sp["strategy"], roots=sp["roots"], params=sp["params"],
                                cagr=s.get("cagr"), sharpe=s.get("sharpe"), vol=s.get("vol"), max_dd=s.get("max_dd"),
                                trades=s.get("trades")))
        return out

    def result(self, run_id: str) -> dict:
        d = self.runs_dir / run_id
        if not (d / "summary.json").exists():
            raise KeyError(run_id)
        daily = pd.read_parquet(d / "daily.parquet")
        tags = pd.read_parquet(d / "tags.parquet")
        eq = daily.nav / daily.nav.iloc[0]
        dd = eq / eq.cummax() - 1
        cum_tags = tags.cumsum()
        idx = [str(x.date()) for x in daily.index]
        vega = {c.split(":", 1)[1]: [_f(v) for v in daily[c]] for c in daily.columns if c.startswith("vega:")}
        yr = daily.ret.groupby(daily.index.year).apply(lambda r: float((1 + r).prod() - 1))
        trades = []
        if (d / "trades.parquet").exists():
            t = pd.read_parquet(d / "trades.parquet").tail(400)
            trades = [dict(day=str(r.day.date()), root=r.root, expiry=str(pd.Timestamp(r.expiry).date()), type=r.type,
                           strike=_f(r.strike), qty=_f(r.qty), price=_f(r.price), cost=_f(r.cost), tag=r.tag,
                           kind=r.kind) for r in t.itertuples()]
        return dict(id=run_id, spec=json.loads((d / "spec.json").read_text()),
                    summary=json.loads((d / "summary.json").read_text()), days=idx,
                    equity=[_f(x) for x in eq], drawdown=[_f(x) for x in dd],
                    tags={c: [_f(v) for v in cum_tags[c]] for c in cum_tags.columns}, vega=vega,
                    annual={str(k): _f(v) for k, v in yr.items()}, trades=trades)
