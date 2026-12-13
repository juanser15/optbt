"""JSON strategy spec (what the web form sends) -> optbt Strategy. Every field is validated with a message that
names the field, so the page can show it next to the input.

{
  "underlying": "SPY",
  "schedule": {"kind": "monthly"} | {"kind": "daily", "time": "10:30"},
  "tenor": {"kind": "nearest_monthly", "min_dte": 28} | {"kind": "nearest_expiry", "min_dte": 0}
           | {"kind": "target_dte", "dte": 30},
  "legs": [{"type": "C"|"P", "by": "delta"|"moneyness"|"strike", "value": 0.40, "qty": 1 | "zero_premium" | "gamma_neutral"}],
  "contracts": 1,
  "hedge": "none" | "daily",
  "settle": "snapshot" | "close",
  "exit": null | {"take_profit": 0.5, "stop_loss": 2.0},
  "costs": {"spread_frac": 0.25, "per_contract": 0.65}
}
"""
from __future__ import annotations

import re

from optbt.spec.rules import ExitAt
from optbt.spec.strategy import (Contracts, Costs, Daily, Hedge, Leg, Monthly, NearestExpiry, NearestMonthly,
                                 Strategy, TargetDTE)


class SpecError(ValueError):
    def __init__(self, field: str, msg: str):
        super().__init__(f"{field}: {msg}")
        self.field, self.msg = field, msg


def _num(d: dict, key: str, field: str, lo=None, hi=None, integer=False):
    if key not in d or d[key] is None or d[key] == "":
        raise SpecError(field, "required")
    try:
        v = int(d[key]) if integer else float(d[key])
    except (TypeError, ValueError):
        raise SpecError(field, f"not a number: {d[key]!r}") from None
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise SpecError(field, f"{v} outside [{lo}, {hi}]")
    return v


def _leg(j: int, d: dict) -> Leg:
    f = f"legs[{j}]"
    t = str(d.get("type", "")).upper()
    if t not in ("C", "P"):
        raise SpecError(f"{f}.type", "must be C or P")
    by = d.get("by", "delta")
    q = d.get("qty", 1)
    if isinstance(q, str) and q not in ("zero_premium", "gamma_neutral"):
        try:
            q = float(q)
            q = int(q) if q.is_integer() else q
        except ValueError:
            raise SpecError(f"{f}.qty", "a number, zero_premium or gamma_neutral") from None
    if not isinstance(q, str) and q == 0:
        raise SpecError(f"{f}.qty", "cannot be 0")
    if by == "delta":
        v = _num(d, "value", f"{f}.value", -1, 1)
        if v == 0 or (t == "C" and v < 0) or (t == "P" and v > 0):
            raise SpecError(f"{f}.value", "calls take a positive delta, puts a negative one")
        return Leg(t, delta=v, qty=q)
    if by == "moneyness":
        return Leg(t, moneyness=_num(d, "value", f"{f}.value", 0.2, 5.0), qty=q)
    if by == "strike":
        return Leg(t, strike=_num(d, "value", f"{f}.value", 0.01), qty=q)
    raise SpecError(f"{f}.by", "delta, moneyness or strike")


def strategy_from_dict(d: dict) -> Strategy:
    sch = d.get("schedule") or {}
    if sch.get("kind") == "monthly":
        schedule = Monthly()
    elif sch.get("kind") == "monthly_opex":
        schedule = Monthly(day="opex")
    elif sch.get("kind") == "daily":
        tm = str(sch.get("time", ""))
        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", tm):
            raise SpecError("schedule.time", "HH:MM")
        schedule = Daily(tm)
    else:
        raise SpecError("schedule.kind", "monthly, monthly_opex or daily")
    ten = d.get("tenor") or {}
    k = ten.get("kind")
    if k == "nearest_monthly":
        tenor = NearestMonthly(min_dte=_num(ten, "min_dte", "tenor.min_dte", 0, 1500, True))
    elif k == "nearest_expiry":
        tenor = NearestExpiry(min_dte=_num(ten, "min_dte", "tenor.min_dte", 0, 1500, True))
    elif k == "target_dte":
        tenor = TargetDTE(_num(ten, "dte", "tenor.dte", 0, 1500, True))
    else:
        raise SpecError("tenor.kind", "nearest_monthly, nearest_expiry or target_dte")
    legs_in = d.get("legs") or []
    if not legs_in:
        raise SpecError("legs", "at least one leg")
    legs = tuple(_leg(j, x) for j, x in enumerate(legs_in))
    kinds = {x.qty for x in legs if isinstance(x.qty, str)}
    if len(kinds) > 1:
        raise SpecError("legs", "use zero_premium or gamma_neutral, not both")
    if kinds and all(isinstance(x.qty, str) for x in legs):
        raise SpecError("legs", "a ratio leg needs at least one leg with a fixed quantity")
    hedge = d.get("hedge", "none")
    if hedge not in ("none", "daily"):
        raise SpecError("hedge", "none or daily")
    settle = d.get("settle", "snapshot")
    if settle not in ("snapshot", "close"):
        raise SpecError("settle", "snapshot or close")
    rules = ()
    ex = d.get("exit")
    if ex:
        tp = ex.get("take_profit")
        sl = ex.get("stop_loss")
        tp = None if tp in (None, "") else _num(ex, "take_profit", "exit.take_profit", 0.01, 100)
        sl = None if sl in (None, "") else _num(ex, "stop_loss", "exit.stop_loss", 0.01, 100)
        if tp is not None or sl is not None:
            rules = (ExitAt(take_profit=tp, stop_loss=sl),)
    c = d.get("costs") or {}
    costs = Costs(spread_frac=_num({"v": c.get("spread_frac", 0.25)}, "v", "costs.spread_frac", 0, 1),
                  per_contract=_num({"v": c.get("per_contract", 0.65)}, "v", "costs.per_contract", 0, 50))
    n = _num({"v": d.get("contracts", 1)}, "v", "contracts", 0.01, 1e6)
    n = int(n) if float(n).is_integer() else n  # same config hash as Contracts(1) written by hand
    und = str(d.get("underlying", "SPY")).upper()
    try:
        return Strategy(und, schedule, legs, tenor, Contracts(n), rules=rules, hedge=Hedge(hedge, "chain"),
                        costs=costs, settle=settle)
    except ValueError as e:
        raise SpecError("legs", str(e)) from None
