"""Backend of Systematic > Intraday & weekly: run any StructureSpec in a background job, keep versioned runs, analyse them.

Runs: <runs>/<name>-vN/{request.json, summary.json, trades.parquet, daily.parquet, contrib.parquet}, never overwritten."""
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

from optbt import events
from optbt.structures import engine as E
from optbt.structures.spec import StructureError, StructureSpec


def clean(o):
    """numpy, NaN and dates -> JSON"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


class StructWorkspace:
    def __init__(self, runs_dir: str, market: str, minute: str | None = None, hourly: str | None = None, cboe: str | None = None, sources: dict | None = None):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.src = dict(sources or {})
        if hourly:
            from optbt.structures.sources import HourSource
            for f in sorted(Path(hourly).glob("smile_*.parquet")):
                r = f.stem[6:]
                self.src[f"hour:{r}"] = HourSource(hourly, r, market)
        if cboe:
            from optbt.structures.sources import QuoteHourSource
            for r in ("SPXW", "SPX"):
                if (Path(cboe) / f"{r}_fwd.parquet").exists():
                    self.src[f"quotes:{r}"] = QuoteHourSource(cboe, r, market)
        if minute:
            from optbt.intraday.data import MinuteStore
            from optbt.structures.sources import MinuteSource
            st = MinuteStore(minute, market)
            for r in sorted(st.roots(), key=lambda x: x != "SPXW"):
                self.src[f"minute:{r}"] = MinuteSource(st, r)
        self.jobs, self._lock = {}, threading.Lock()

    def info(self):
        out = []
        for k, s in self.src.items():
            d = s.days()
            if d:
                out.append(dict(id=k, root=s.root, kind=s.kind, label=f"{'SPX' if s.root == 'SPXW' else s.root} · {s.label}", first=d[0], last=d[-1], days=len(d)))
        return clean(dict(sources=out, events={k: dict(n=len(v), coverage=events.COVERAGE[k]) for k, v in events.EVENTS.items()}))

    def start(self, req: dict) -> dict:
        if req.get("source") not in self.src:
            raise StructureError("source", f"unknown data source {req.get('source')!r}")
        spec = StructureSpec.from_dict(dict(req.get("spec") or {}, root=self.src[req["source"]].root))
        nav = float(req.get("nav") or 1e6)
        if nav <= 0:
            raise StructureError("nav", "account must be positive")
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = dict(id=jid, status="running", stage="starting")
        threading.Thread(target=self._work, args=(jid, req, spec, nav), daemon=True).start()
        return self.jobs[jid]

    def _work(self, jid, req, spec, nav):
        j = self.jobs[jid]
        try:
            with self._lock:
                s, a, b = self.src[req["source"]], req.get("start") or None, req.get("end") or None
                note = []
                if req.get("calmest"):
                    from optbt.structures.sources import calmest
                    j["stage"] = "finding the calmest stretch"
                    a, b, v = calmest(s, int(req["calmest"]))
                    note = [f"calmest {int(req['calmest'])}-day stretch by intraday range: {a.date()} to {b.date()}, average range {v:.2%}. Picked with hindsight."]
                if s.kind in ("hour", "quotes") and spec.dte == 0 and (spec.take_profit or spec.stop_loss or spec.touch):
                    note.append("Warning: same-day exits checked only once an hour. Do not trust this result; use the 1-minute data.")
                r = E.run_structure(spec, s, a, b, nav, lambda k, n: j.update(stage=f"day {k} of {n}"))
            if r.trades.empty:
                raise ValueError("no trades. " + "; ".join(r.notes[:4]))
            d = self._dir(req.get("name") or "structure")
            r.trades.to_parquet(d / "trades.parquet"); r.daily.to_parquet(d / "daily.parquet"); r.contrib.to_parquet(d / "contrib.parquet")
            (d / "request.json").write_text(json.dumps(req, indent=1))
            sm = dict(E.stats(r.daily.ret), **E.trade_stats(r.trades), start=r.daily.index[0], end=r.daily.index[-1], notes=note + r.notes[:20], source=req["source"], created=time.time())
            (d / "summary.json").write_text(json.dumps(clean(sm), indent=1))
            j.update(status="done", stage="done", run_id=d.name)
        except Exception as e:  # shown on the page
            j.update(status="error", stage="error", error=str(e) or type(e).__name__, field=getattr(e, "field", None), trace=traceback.format_exc()[-1500:])

    def _dir(self, name):
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "structure"
        v = 1
        while (self.runs_dir / f"{slug}-v{v}").exists():
            v += 1
        d = self.runs_dir / f"{slug}-v{v}"
        d.mkdir()
        return d

    def list_runs(self):
        out = []
        for d in self.runs_dir.iterdir():
            if (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                s.pop("notes", None)
                out.append(dict(id=d.name, **s))
        return sorted(out, key=lambda x: -x.get("created", 0))

    def _path(self, rid) -> Path:
        d = self.runs_dir / Path(rid).name
        if not (d / "summary.json").exists():
            raise KeyError(rid)
        return d

    def result(self, rid: str, drop: int = 5) -> dict:
        d = self._path(rid)
        r = E.StructureResult(pd.read_parquet(d / "trades.parquet"), pd.read_parquet(d / "daily.parquet"), pd.read_parquet(d / "contrib.parquet"), [])
        drop = max(0, min(int(drop), len(r.trades) - 1))
        w = E.worst(r.trades, drop)
        x = E.without(r, w.id)
        rest = r.trades[~r.trades.id.isin(w.id)]
        req = json.loads((d / "request.json").read_text())

        def curve(s):
            e = (1 + s).cumprod()
            return dict(eq=(e - 1).round(6).tolist(), dd=(e / e.cummax().clip(lower=1) - 1).round(6).tolist())
        yr = []
        for y, g in r.daily.ret.groupby(r.daily.index.year):
            t = r.trades[r.trades.exit.dt.year == y]
            yr.append(dict(year=y, ret=(1 + g).prod() - 1, vol=g.std() * 252 ** .5, max_dd=E.stats(g)["max_dd"], trades=len(t), win=(t.points > 0).mean() if len(t) else None, points=t.points.sum()))
        why = r.trades.groupby("why").agg(n=("id", "size"), points=("points", "mean")).reset_index().to_dict("records")
        scope = ((req.get("spec") or {}).get("dte") or {}).get("max") or 0
        return clean(dict(id=rid, request=req, summary=json.loads((d / "summary.json").read_text()), dates=[str(i.date()) for i in r.daily.index],
                          curve=curve(r.daily.ret), curve_ex=curve(x), ex=dict(E.stats(x), **E.trade_stats(rest)), drop=drop, worst=w.to_dict("records"),
                          events=E.by_event(r.trades, "life" if float(scope or 0) > 0 else "entry"), events_scope="life" if float(scope or 0) > 0 else "entry", years=yr, why=why,
                          hist=(r.trades.ret * 100).round(4).tolist(), trades=r.trades.sort_values("entry", ascending=False).head(250).to_dict("records")))

    def csv(self, rid):
        t = pd.read_parquet(self._path(rid) / "trades.parquet")
        c = lambda m: pd.to_datetime((m + 570) * 60, unit="s").dt.strftime("%H:%M")
        return t.assign(entry_m=c(t.entry_m), exit_m=c(t.exit_m)).rename(columns=dict(entry_m="entry_time", exit_m="exit_time")).to_csv(index=False)
