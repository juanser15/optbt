"""Try many versions of one test: every combination of the values given for one to three settings."""
from __future__ import annotations

import copy
import itertools
import re

import numpy as np
import pandas as pd

from optbt.structures import engine as E
from optbt.structures.spec import StructureError, StructureSpec

LIMIT = 200


def _legs(pick, put):
    def f(d, v):
        n = 0
        for l in d["legs"]:
            if pick(l):
                put(l, v); n += 1
        if not n:
            raise StructureError("sweep", "this structure has no leg of that kind")
    return f


def _put(sec, key, **more):
    def f(d, v):
        d[sec] = dict(d.get(sec) or {}, **{key: v}, **more)
    return f


def _dte(d, v):
    t = d.get("dte") or {}
    c = float(t.get("target") or 0)
    lo, hi = c - float(t.get("min") if t.get("min") not in (None, "") else c), float(t.get("max") if t.get("max") not in (None, "") else c) - c
    d["dte"] = dict(target=int(v), min=int(max(0, v - lo)), max=int(v + hi))


def _filter(i):
    def f(d, v):
        if len(d.get("filters") or []) <= i:
            raise StructureError("sweep", f"add market filter {i + 1} first")
        d["filters"][i]["value"] = v
    return f


def _wing(l, v):
    l["value"] = abs(v) * (1 if float(l["value"]) > 0 else -1)


off = lambda l: str(l.get("by", "")).startswith("offset")
AXES = {
    "short_delta": dict(label="Delta of the sold legs", ex="0.10, 0.15, 0.20", f=_legs(lambda l: l.get("by", "delta") == "delta" and float(l["qty"]) < 0, lambda l, v: l.update(value=v))),
    "long_delta": dict(label="Delta of the bought legs", ex="0.05, 0.10", f=_legs(lambda l: l.get("by", "delta") == "delta" and float(l["qty"]) > 0, lambda l, v: l.update(value=v))),
    "wing": dict(label="Wing width (offset legs)", ex="0.25, 0.5, 1", f=_legs(off, _wing)),
    "dte": dict(label="Days to expiry", ex="7, 14, 30", f=_dte),
    "entry_time": dict(label="Entry time", ex="10:30, 11:30, 13:30", f=_put("entry", "time"), time=True),
    "weekday": dict(label="Entry weekday (0 = Mon)", ex="0, 1, 2, 3, 4", f=lambda d, v: _put("entry", "weekdays")(d, [int(v)])),
    "min_credit_pct": dict(label="Minimum credit, % of width", ex="0, 10, 20", f=_put("entry", "min_credit_pct")),
    "take_profit": dict(label="Take profit ×", ex="0, 0.25, 0.5", f=_put("exit", "take_profit")),
    "stop_loss": dict(label="Stop loss ×", ex="0, 1, 2, 3", f=_put("exit", "stop_loss")),
    "touch": dict(label="Close on touch (0 / 1)", ex="0, 1", f=lambda d, v: _put("exit", "touch")(d, bool(v))),
    "exit_time": dict(label="Closing time", ex="12:00, 14:00, 15:30", f=_put("exit", "time", mode="time"), time=True),
    "exit_dte": dict(label="Close with this many days left", ex="0, 7, 14", f=_put("exit", "dte", mode="time")),
    "fill": dict(label="Fill (0 mid, 1 cross)", ex="0, 0.5, 1", f=_put("fills", "spread_frac")),
    "filter1": dict(label="Level of market filter 1", ex="15, 20, 25", f=_filter(0)),
    "filter2": dict(label="Level of market filter 2", ex="-2, 0, 2", f=_filter(1)),
    "hedge_every": dict(label="Delta hedge every (minutes, 0 = none)", ex="0, 30, 60", f=lambda d, v: d.update(hedge=dict(d.get("hedge") or {}, mode="interval" if v else "none", every=v or 60))),
    "hedge_band": dict(label="Delta hedge band (0 = none)", ex="0, 0.05, 0.10", f=lambda d, v: d.update(hedge=dict(d.get("hedge") or {}, mode="band" if v else "none", band=v or .05))),
}


def expand(base: dict, axes: list) -> list:
    """-> [({key: value}, spec dict)]"""
    if not axes or len(axes) > 3:
        raise StructureError("sweep", "choose one to three settings to vary")
    if len({a.get("key") for a in axes}) < len(axes):
        raise StructureError("sweep", "each setting can be used once")
    V = []
    for a in axes:
        A = AXES.get(a.get("key"))
        if A is None:
            raise StructureError("sweep", f"unknown setting {a.get('key')!r}")
        w = [x for x in re.split(r"[,;\s]+", str(a.get("values") or "").strip()) if x]
        try:
            v = list(dict.fromkeys(w if A.get("time") else [float(x) for x in w]))
        except ValueError as e:
            raise StructureError("sweep", f"{A['label']}: values must be numbers separated by commas") from e
        if not v:
            raise StructureError("sweep", f"{A['label']}: give at least one value")
        V.append(v)
    n = int(np.prod([len(v) for v in V]))
    if n > LIMIT:
        raise StructureError("sweep", f"{n} combinations; the limit is {LIMIT}")
    out = []
    for c in itertools.product(*V):
        d = copy.deepcopy(base)
        for a, v in zip(axes, c):
            AXES[a["key"]]["f"](d, v)
        out.append(({a["key"]: v for a, v in zip(axes, c)}, d))
    return out


def run_sweep(combos, root, source, start=None, end=None, nav0=1e6, progress=None, market=None) -> list:
    """rows of results in the order given; an impossible combination gets an `error` instead"""
    rows, ok = [], []
    for v, d in combos:
        r = dict(values=v, spec=d)
        try:
            ok.append((r, StructureSpec.from_dict(dict(d, root=root))))
        except StructureError as e:
            r["error"] = str(e)
        rows.append(r)
    if not ok:
        raise StructureError("sweep", "no valid combination: " + rows[0]["error"])
    res = E.run_many([s for _, s in ok], source, start, end, nav0, progress, market)
    for (r, _), x in zip(ok, res):
        if x.trades.empty:
            r["error"] = "no trades"
            continue
        n = len(x.daily) // 2
        r.update(E.stats(x.daily.ret), **E.trade_stats(x.trades), sharpe_1st=E.stats(x.daily.ret[:n])["sharpe"] if n > 2 else None, sharpe_2nd=E.stats(x.daily.ret[n:])["sharpe"] if n > 2 else None)
    return rows
