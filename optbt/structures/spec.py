"""StructureSpec: everything a structure test needs, validated, from a plain dict (the form in the app sends exactly this).

legs      list of {type C|P, qty (+buy, -sell), by, value, ref, dte}
          by = delta    value = |delta| at entry
               pct      value = % of the forward away from it (signed: -1 is 1% below)
               points   value = index points from the forward (signed)
               offset   value = points from the strike of leg number `ref` (1-based, earlier leg); always at least one listed strike beyond
               offset_pct  same, in % of the forward
          dte: optional target days for this leg only (calendars)
dte       {target, min, max} calendar days; the listed expiry nearest to target inside [min, max]
entry     {time "10:00", weekdays [0..4] (empty = every day), max_open, min_credit points, min_credit_pct % of the wing width; 0 = off}
filters   list of {var, op > or <, value, n}: market conditions at the previous close, all must hold (optbt/structures/market.py)
hedge     {mode none|interval|daily|band, every minutes, time, band package delta, cost points per unit traded (0.15 S&P, 0.01 ETF)}: delta hedge in the underlying
exit      {mode expiry|time, time "15:50", dte (close when this many days are left), take_profit, stop_loss, touch}
          take_profit / stop_loss are multiples of the premium at entry, options only and measured mid to mid, so they fire at the same
          moment whatever fill you assume (0.5 = half the credit earned; 1.0 = lost one credit). 0 = off
fills     {spread_frac 0 = mid .. 1 = pay the full half-spread, commission $ per contract}
size      {kind max_loss|notional|contracts, value, when {mult, filters}}   max_loss/notional in % of the account; when: the size is multiplied by mult on days when all its filters hold
skip      {events [FOMC, jobs, CPI, chair], scope entry|life, dates [..]}"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from optbt.events import EVENTS


class StructureError(ValueError):
    def __init__(self, fld, msg):
        super().__init__(msg)
        self.field = fld


FILTERS = {
    "vix": dict(label="VIX", unit=""),
    "vix_rank": dict(label="VIX percentile, 1 year", unit="0-100"),
    "vix_ts": dict(label="VIX / VIX3M", unit="above 1 = inverted"),
    "rv": dict(label="S&P realized vol", unit="%", n=20),
    "vix_rv": dict(label="VIX minus realized vol", unit="vol points", n=20),
    "trend": dict(label="S&P vs its average", unit="% above", n=50),
    "ret": dict(label="S&P return", unit="%", n=5),
    "dd": dict(label="S&P below its 1-year high", unit="% (negative)"),
}
HEDGE_COST = {"SPXW": 0.15, "SPX": 0.15}      # index points per unit; anything else is an ETF: 0.01 dollars a share
BY = ("delta", "pct", "points", "offset", "offset_pct")


def hhmm(x) -> int:
    try:
        h, m = str(x).split(":")
        return int(h) * 60 + int(m) - 570
    except ValueError as e:
        raise StructureError("time", f"time must look like 10:00, got {x!r}") from e


def _num(d, k, default, fld, lo=None, hi=None):
    v = d.get(k, default)
    if v in ("", None):
        v = default
    try:
        v = float(v)
    except (TypeError, ValueError) as e:
        raise StructureError(fld, f"{fld} must be a number") from e
    if (lo is not None and v < lo) or (hi is not None and v > hi) or v != v:
        raise StructureError(fld, f"{fld} must be between {lo} and {hi}" if hi is not None else f"{fld} must be at least {lo}")
    return v


@dataclass(frozen=True)
class Leg:
    type: str
    qty: float
    by: str
    value: float
    ref: int | None = None
    dte: int | None = None


@dataclass(frozen=True)
class Rule:
    var: str
    op: str
    value: float
    n: int = 0


@dataclass(frozen=True)
class StructureSpec:
    root: str
    legs: tuple
    dte: int = 0
    dte_min: int = 0
    dte_max: int = 0
    entry_m: int = 30
    weekdays: tuple = ()
    max_open: int = 1
    exit_mode: str = "expiry"
    exit_m: int = 380
    exit_dte: int = 0
    take_profit: float = 0.0
    stop_loss: float = 0.0
    touch: bool = False
    spread_frac: float = 0.0
    commission: float = 0.65
    size_kind: str = "max_loss"
    size: float = 1.0
    skip_events: tuple = ()
    skip_scope: str = "entry"
    skip_dates: frozenset = field(default_factory=frozenset)
    min_credit: float = 0.0
    min_credit_pct: float = 0.0
    filters: tuple = ()
    hedge: str = "none"
    hedge_every: int = 60
    hedge_m: int = 360
    hedge_band: float = 0.05
    hedge_cost: float = 0.15
    when: tuple = ()
    when_mult: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "StructureSpec":
        legs = []
        for i, l in enumerate(d.get("legs") or []):
            f = f"legs[{i}]"
            ty, by = str(l.get("type", "")).upper()[:1], l.get("by", "delta")
            if ty not in ("C", "P"):
                raise StructureError(f, "leg type must be C or P")
            if by not in BY:
                raise StructureError(f, f"strike rule must be one of {BY}")
            q, v = _num(l, "qty", 0, f), _num(l, "value", 0, f)
            if q == 0:
                raise StructureError(f, "leg quantity cannot be 0")
            if by == "delta" and not 0 < v < 1:
                raise StructureError(f, "delta must be between 0 and 1 (0.15 = 15 delta)")
            ref = None
            if by.startswith("offset"):
                ref = int(_num(l, "ref", i, f)) - 1
                if not 0 <= ref < i:
                    raise StructureError(f, "an offset leg must point to an earlier leg")
                if v == 0:
                    raise StructureError(f, "offset cannot be 0")
            ld = l.get("dte")
            legs.append(Leg(ty, q, by, v, ref, None if ld in (None, "") else int(ld)))
        if not legs:
            raise StructureError("legs", "add at least one leg")
        t, e, x, fi, s, k = (d.get(n) or {} for n in ("dte", "entry", "exit", "fills", "size", "skip"))
        tgt = int(_num(t, "target", 0, "dte", 0))
        lo, hi = int(_num(t, "min", tgt, "dte", 0)), int(_num(t, "max", tgt, "dte", 0))
        if not lo <= tgt <= hi:
            raise StructureError("dte", "days to expiry: min <= target <= max")
        ev = tuple(k.get("events") or ())
        if set(ev) - set(EVENTS):
            raise StructureError("skip", f"unknown events {sorted(set(ev) - set(EVENTS))}")
        kind, mode = s.get("kind", "max_loss"), x.get("mode", "expiry")
        if kind not in ("max_loss", "notional", "contracts"):
            raise StructureError("size", "size must be max_loss, notional or contracts")
        if mode not in ("expiry", "time"):
            raise StructureError("exit", "exit must be expiry or time")
        if k.get("scope", "entry") not in ("entry", "life"):
            raise StructureError("skip", "skip scope must be entry or life")
        if kind == "max_loss" and len({l.dte for l in legs}) > 1:
            raise StructureError("size", "max-loss sizing needs one expiry for all legs; use notional for calendars")
        try:
            dates = frozenset(pd.to_datetime(list(k.get("dates") or [])))
        except ValueError as er:
            raise StructureError("skip", f"bad date in the skip list: {er}") from er
        rules, w = [], s.get("when") or {}
        for r in list(d.get("filters") or []) + list(w.get("filters") or []):
            v = str(r.get("var", ""))
            if v not in FILTERS and not (v.startswith("file:") and len(v) > 5):
                raise StructureError("filters", f"unknown market filter {v!r}")
            if r.get("op") not in (">", "<"):
                raise StructureError("filters", "a filter compares with > or <")
            if r.get("value") in (None, ""):
                raise StructureError("filters", "a filter needs a number to compare with")
            has_n = "n" in FILTERS.get(v, {})
            rules.append(Rule(v, r["op"], _num(r, "value", 0, "filters"), int(_num(r, "n", FILTERS[v]["n"], "filters", 1, 500)) if has_n else 0))
            if v in ("rv", "vix_rv") and rules[-1].n < 5:
                raise StructureError("filters", "realized vol needs at least 5 days")
        nf, h = len(d.get("filters") or []), d.get("hedge") or {}
        hm = h.get("mode") or "none"
        if hm not in ("none", "interval", "daily", "band"):
            raise StructureError("hedge", "hedge must be none, interval, daily or band")
        mcp = _num(e, "min_credit_pct", 0, "min_credit_pct", 0, 99)
        if mcp and (len({l.dte for l in legs}) > 1):
            raise StructureError("min_credit_pct", "a minimum in % of the width needs one expiry for all legs; use points")
        sp = cls(str(d.get("root", "SPXW")).upper(), tuple(legs), tgt, lo, hi, hhmm(e.get("time", "10:00")),
                 tuple(sorted({int(w) for w in e.get("weekdays") or ()})), int(_num(e, "max_open", 1, "max_open", 1)), mode,
                 hhmm(x.get("time") or "15:50"), int(_num(x, "dte", 0, "exit", 0)), _num(x, "take_profit", 0, "take_profit", 0),
                 _num(x, "stop_loss", 0, "stop_loss", 0), bool(x.get("touch")), _num(fi, "spread_frac", 0, "spread_frac", 0, 2),
                 _num(fi, "commission", 0.65, "commission", 0), kind, _num(s, "value", 1, "size", 1e-9), ev, k.get("scope", "entry"), dates,
                 _num(e, "min_credit", 0, "min_credit", 0), mcp, tuple(rules[:nf]), hm, int(_num(h, "every", 60, "hedge", 1)), hhmm(h.get("time") or "15:30"),
                 _num(h, "band", 0.05, "hedge", 0.001), _num(h, "cost", HEDGE_COST.get(str(d.get("root", "SPXW")).upper(), 0.01), "hedge", 0), tuple(rules[nf:]), _num(w, "mult", 1, "size", 0, 10))
        if not 1 <= sp.entry_m < 390:
            raise StructureError("time", "entry must be between 09:31 and 15:59 New York")
        if mode == "time" and not 1 < sp.exit_m <= 390:
            raise StructureError("time", "exit must be between 09:32 and 16:00 New York")
        if mode == "time" and sp.dte == 0 and sp.exit_m <= sp.entry_m:
            raise StructureError("time", "a same-day exit must come after the entry")
        if mode == "time" and sp.exit_dte > sp.dte_min:
            raise StructureError("exit", "days left at exit cannot exceed the shortest expiry you allow")
        return sp
