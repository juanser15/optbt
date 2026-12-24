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
from optbt.structures import portfolio as PF
from optbt.structures import sweep as W
from optbt.structures.market import MarketData
from optbt.structures.spec import FILTERS, HEDGE_COST, StructureError, StructureSpec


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
        self.market, self.assets = MarketData(market), PF.Assets(market)
        self.jobs, self._lock = {}, threading.Lock()

    def info(self):
        out = []
        for k, s in self.src.items():
            d = s.days()
            if d:
                out.append(dict(id=k, root=s.root, kind=s.kind, label=f"{'SPX' if s.root == 'SPXW' else s.root} · {s.label}", first=d[0], last=d[-1], days=len(d), hedge_cost=HEDGE_COST.get(s.root, 0.01), etf=s.root not in HEDGE_COST))
        return clean(dict(sources=out, events={k: dict(n=len(v), coverage=events.COVERAGE[k]) for k, v in events.EVENTS.items()},
                          filters=[dict(id=k, **(FILTERS.get(k) or dict(label=k[5:] + " (your file)", unit=""))) for k in self.market.available()],
                          axes=[dict(id=k, label=a["label"], ex=a["ex"]) for k, a in W.AXES.items()], sweep_limit=W.LIMIT, assets=self.assets.names(),
                          combo=PF.COMBO["source"] in self.src and set(PF.COMBO["signals"]) <= set(self.market.available())))

    def start(self, req: dict) -> dict:
        if req.get("source") not in self.src:
            raise StructureError("source", f"unknown data source {req.get('source')!r}")
        spec = StructureSpec.from_dict(dict(req.get("spec") or {}, root=self.src[req["source"]].root))
        nav = self._nav(req)
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = dict(id=jid, status="running", stage="starting")
        threading.Thread(target=self._work, args=(jid, req, spec, nav), daemon=True).start()
        return self.jobs[jid]

    @staticmethod
    def _nav(req):
        nav = float(req.get("nav") or 1e6)
        if nav <= 0:
            raise StructureError("nav", "account must be positive")
        return nav

    def _period(self, req, spec, j):
        """-> source, start, end, notes"""
        s, a, b, note = self.src[req["source"]], req.get("start") or None, req.get("end") or None, []
        if req.get("calmest"):
            from optbt.structures.sources import calmest
            j["stage"] = "finding the calmest stretch"
            a, b, v = calmest(s, int(req["calmest"]))
            note = [f"calmest {int(req['calmest'])}-day stretch by intraday range: {a.date()} to {b.date()}, average range {v:.2%}. Picked with hindsight."]
        if s.kind in ("hour", "quotes") and spec.dte == 0 and (spec.take_profit or spec.stop_loss or spec.touch or spec.hedge != "none"):
            note.append("Warning: same-day exits and hedges are only checked once an hour here. Do not trust this result; use the 1-minute data.")
        return s, a, b, note

    # ---- sweeps ----
    def start_sweep(self, req: dict) -> dict:
        if req.get("source") not in self.src:
            raise StructureError("source", f"unknown data source {req.get('source')!r}")
        combos, nav = W.expand(dict(req.get("spec") or {}), req.get("axes") or []), self._nav(req)
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = dict(id=jid, status="running", stage="starting")
        threading.Thread(target=self._sweep, args=(jid, req, combos, nav), daemon=True).start()
        return self.jobs[jid]

    def _sweep(self, jid, req, combos, nav):
        j = self.jobs[jid]
        try:
            with self._lock:
                root = self.src[req["source"]].root
                specs = []
                for _, d in combos:
                    try:
                        specs.append(StructureSpec.from_dict(dict(d, root=root)))
                    except StructureError:
                        pass
                note, a, b, s = [], None, None, self.src[req["source"]]
                for sp in sorted(specs, key=lambda x: (x.dte, x.take_profit == x.stop_loss == 0 and not x.touch and x.hedge == "none"))[:1]:
                    s, a, b, note = self._period(req, sp, j)
                rows = W.run_sweep(combos, root, s, a, b, nav, lambda k, n: j.update(stage=f"{len(combos)} combinations · day {k} of {n}"), self.market)
            d = self._dir(req.get("name") or "sweep", self.runs_dir / "_sweeps")
            days = [x for x in s.days() if (a is None or x >= pd.Timestamp(a)) and (b is None or x <= pd.Timestamp(b))]
            out = dict(id=d.name, request=req, rows=rows, notes=note, start=days[0], end=days[-1], days=len(days), created=time.time())
            (d / "sweep.json").write_text(json.dumps(clean(out)))
            j.update(status="done", stage="done", sweep_id=d.name)
        except Exception as e:  # shown on the page
            j.update(status="error", stage="error", error=str(e) or type(e).__name__, field=getattr(e, "field", None), trace=traceback.format_exc()[-1500:])

    def list_sweeps(self):
        out = []
        for f in (self.runs_dir / "_sweeps").glob("*/sweep.json"):
            s = json.loads(f.read_text())
            out.append(dict(id=s["id"], n=len(s["rows"]), axes=[a["key"] for a in s["request"]["axes"]], start=s["start"], end=s["end"], created=s["created"]))
        return sorted(out, key=lambda x: -x["created"])

    def get_sweep(self, sid):
        f = self.runs_dir / "_sweeps" / Path(sid).name / "sweep.json"
        if not f.exists():
            raise KeyError(sid)
        return json.loads(f.read_text())

    def sweep_csv(self, sid):
        s = self.get_sweep(sid)
        return pd.DataFrame([dict(r["values"], **{k: v for k, v in r.items() if k not in ("values", "spec")}) for r in s["rows"]]).to_csv(index=False)

    def _save(self, name, r, req, note) -> str:
        if r.trades.empty:
            raise ValueError("no trades. " + "; ".join(r.notes[:4]))
        d = self._dir(name)
        r.trades.to_parquet(d / "trades.parquet"); r.daily.to_parquet(d / "daily.parquet"); r.contrib.to_parquet(d / "contrib.parquet")
        (d / "request.json").write_text(json.dumps(req, indent=1))
        sm = dict(E.stats(r.daily.ret), **E.trade_stats(r.trades), start=r.daily.index[0], end=r.daily.index[-1], notes=note + r.notes[:20], source=req["source"], created=time.time())
        (d / "summary.json").write_text(json.dumps(clean(sm), indent=1))
        return d.name

    def _work(self, jid, req, spec, nav):
        j = self.jobs[jid]
        try:
            with self._lock:
                s, a, b, note = self._period(req, spec, j)
                r = E.run_structure(spec, s, a, b, nav, lambda k, n: j.update(stage=f"day {k} of {n}"), self.market)
            j.update(status="done", stage="done", run_id=self._save(req.get("name") or "structure", r, req, note))
        except Exception as e:  # shown on the page
            j.update(status="error", stage="error", error=str(e) or type(e).__name__, field=getattr(e, "field", None), trace=traceback.format_exc()[-1500:])

    # ---- portfolio: a base with runs on top ----
    def portfolio(self, req: dict) -> dict:
        ov = []
        for o in (req.get("overlays") or [])[:12]:
            d, k = self._path(o["run"]), float(o.get("mult") or 0)
            if not 0 <= k <= 20:
                raise StructureError("overlays", "the size multiple goes from 0 to 20")
            ov.append((d.name, pd.read_parquet(d / "daily.parquet").ret, k, pd.read_parquet(d / "trades.parquet", columns=["entry"])))
        if len({n for n, *_ in ov}) != len(ov):
            raise StructureError("overlays", "the same run is there twice")
        return clean(PF.combine(self.assets, self.market, ov, dict(req.get("base") or {}), list(req.get("bench") or [])[:4], req.get("start") or None, req.get("end") or None))

    def start_combo(self, extra=False, ivrv=False, split=False, hedge=False, cap=False) -> dict:
        """run the legs of Combo Signals Condor and keep them as normal runs"""
        c = PF.COMBO
        if c["source"] not in self.src or not set(c["signals"]) <= set(self.market.available()):
            raise StructureError("combo", "it needs the hourly SPX data and the regime and MGEX files in the signals folder")
        if (ivrv or hedge) and c["ivrv"] not in self.market.available():
            raise StructureError("combo", "the implied over realized leg needs implicita-vs-realizada-percentil.csv in the signals folder")
        S, have = PF.combo_specs(*map(bool, (extra, ivrv, split, hedge, cap))), []
        for n, d in S:                                                      # legs already run with these same rules are used as they are
            have.append(next((r["id"] for r in self.list_runs() if (q := self._req(r["id"])).get("name") == n and q.get("spec") == d and q.get("start") == c["start"] and q.get("end") == str(self.src[c["source"]].days()[-1].date())), None))
        if all(have):
            return dict(id="", status="done", stage="done", run_ids=have)
        jid = uuid.uuid4().hex[:10]
        self.jobs[jid] = dict(id=jid, status="running", stage="starting")
        threading.Thread(target=self._combo, args=(jid, c, S), daemon=True).start()
        return self.jobs[jid]

    def _req(self, rid) -> dict:
        f = self._path(rid) / "request.json"
        return json.loads(f.read_text()) if f.exists() else {}

    def plan(self, asof=None, account=1e6, size=1.0) -> dict:
        if not {*PF.COMBO["signals"], PF.COMBO["ivrv"]} <= set(self.market.available()):
            raise StructureError("plan", "it needs the regime, MGEX and implied over realized files in the signals folder")
        if not (0 < account <= 1e10 and 0 < size <= 20):
            raise StructureError("plan", "account or size out of range")
        return clean(PF.plan(self.market, asof or None, account, size))

    def _combo(self, jid, c, S):
        j = self.jobs[jid]
        try:
            with self._lock:
                src = self.src[c["source"]]
                R = E.run_many([StructureSpec.from_dict(dict(d, root=src.root)) for _, d in S], src, c["start"], None, 1e6, lambda k, n: j.update(stage=f"day {k} of {n}"), self.market)
            ids = [self._save(n, r, dict(source=c["source"], nav=1e6, name=n, start=c["start"], end=str(src.days()[-1].date()), spec=d), []) for (n, d), r in zip(S, R)]
            j.update(status="done", stage="done", run_ids=ids)
        except Exception as e:  # shown on the page
            j.update(status="error", stage="error", error=str(e) or type(e).__name__, field=getattr(e, "field", None), trace=traceback.format_exc()[-1500:])

    def _dir(self, name, base=None):
        base = base or self.runs_dir
        base.mkdir(exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "structure"
        v = 1
        while (base / f"{slug}-v{v}").exists():
            v += 1
        d = base / f"{slug}-v{v}"
        d.mkdir()
        return d

    def list_runs(self):
        out = []
        for d in self.runs_dir.iterdir():
            if (d / "summary.json").exists():
                s = json.loads((d / "summary.json").read_text())
                s.pop("notes", None)
                if "sortino" not in s:                                      # runs saved before this number existed
                    s["sortino"] = clean(E.sortino(pd.read_parquet(d / "daily.parquet").ret))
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

    def pdf(self, rid, lang="es", compare=()):
        from optbt.structures.report import build
        rs = [self.result(rid, 5)] + [self.result(c, 0) for c in compare if c != rid][:4]
        return build(rs, lang)

    def csv(self, rid):
        t = pd.read_parquet(self._path(rid) / "trades.parquet")
        c = lambda m: pd.to_datetime((m + 570) * 60, unit="s").dt.strftime("%H:%M")
        return t.assign(entry_m=c(t.entry_m), exit_m=c(t.exit_m)).rename(columns=dict(entry_m="entry_time", exit_m="exit_time")).to_csv(index=False)
