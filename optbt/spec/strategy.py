"""Declarative strategy spec (frozen dataclasses). Units: deltas as vendor deltas (puts negative), qty in contracts
(100 shares each, long positive), money in $, DTE in calendar days."""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sysconfig
from dataclasses import dataclass, field, fields, is_dataclass
from functools import cached_property
from typing import Callable, Literal, Union

import numpy as np
import pandas as pd

from optbt.spec.rules import KeepIf, MinResetGap, NoResetBelowDTE


# ---- schedules ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Monthly:
    """Roll once a month at the clock snapshot (last regular snapshot on half days) of
    day='first_trading': the first trading day of the month, or
    day='opex': the standard monthly expiry day (third Friday; the previous session when that Friday is a holiday)."""
    day: Literal["first_trading", "opex"] = "first_trading"

    def __post_init__(self):
        if self.day not in ("first_trading", "opex"):
            raise ValueError(f"Monthly.day must be 'first_trading' or 'opex', got {self.day!r}")
    time: str = "15:30"


@dataclass(frozen=True)
class Daily:
    """Open a new book every trading day at the first snapshot at or after `time` (HH:MM, New York). On the 1m clock
    that is the minute itself; on coarser clocks the next snapshot. Days without such a snapshot are skipped."""
    time: str = "10:30"


@dataclass(frozen=True)
class RollDates:
    """Explicit roll dates (YYYY-MM-DD), optionally with the expiry to trade on each (for FromSchedule)."""
    dates: tuple[str, ...]
    expiries: tuple[str, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "dates", tuple(str(d) for d in self.dates))
        if self.expiries is not None:
            object.__setattr__(self, "expiries", tuple(str(e) for e in self.expiries))
            if len(self.expiries) != len(self.dates):
                raise ValueError(f"RollDates: {len(self.dates)} dates but {len(self.expiries)} expiries")

    @classmethod
    def from_csv(cls, path: str, date_col: str = "td", expiry_col: str | None = "exp") -> "RollDates":
        r = pd.read_csv(path)
        return cls(tuple(r[date_col].astype(str)), tuple(r[expiry_col].astype(str)) if expiry_col else None)


# ---- legs and tenor --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Leg:
    """One option leg, selected by exactly one of delta / moneyness (K/S) / strike.
    qty: contracts (signed), or "zero_premium" = one shared ratio for all such legs that makes the entry premium 0 at
    mid (|premium of the numeric legs| / premium of the ratio legs, signed opposite to the numeric legs' net premium),
    or "gamma_neutral" = one shared quantity for all such legs that makes the book's vendor gamma 0 at entry.
    gamma_match=True picks this leg's strike (out of the money: calls above spot, puts below) so that its vendor gamma
    times qty offsets the other legs' gamma as closely as the listed strikes allow (one such leg, numeric qty)."""
    type: str
    delta: float | None = None
    moneyness: float | None = None
    strike: float | None = None
    qty: Union[float, str] = 1
    gamma_match: bool = field(default=False, metadata={"canon_omit_default": True})

    def __post_init__(self):
        if self.type not in ("C", "P"):
            raise ValueError(f"Leg.type must be 'C' or 'P', got {self.type!r}")
        n = sum(x is not None for x in (self.delta, self.moneyness, self.strike)) + int(bool(self.gamma_match))
        if n != 1:
            raise ValueError(f"Leg needs exactly one of delta/moneyness/strike/gamma_match, got {n}")
        if isinstance(self.qty, str) and self.qty not in ("zero_premium", "gamma_neutral"):
            raise ValueError(f"Leg.qty must be a number, 'zero_premium' or 'gamma_neutral', got {self.qty!r}")


def check_gamma_neutral(legs) -> None:
    """A gamma_neutral book has one or more gamma_neutral legs (sharing one quantity), at least one numeric leg and no
    zero_premium leg; a
    gamma_match book has one gamma_match leg with a numeric qty and at least one other leg."""
    gm = [l for l in legs if l.gamma_match]
    if gm and (len(gm) > 1 or isinstance(gm[0].qty, str) or len(legs) < 2):
        raise ValueError("a gamma_match book needs exactly one gamma_match leg (numeric qty) and at least one other leg")
    gn = sum(l.qty == "gamma_neutral" for l in legs)
    if gn == 0:
        return
    if not any(not isinstance(l.qty, str) for l in legs) or any(l.qty == "zero_premium" for l in legs):
        raise ValueError("a gamma_neutral book needs at least one numeric leg and no zero_premium leg")


@dataclass(frozen=True)
class TargetDTE:
    dte: int


@dataclass(frozen=True)
class NearestMonthly:
    """Nearest standard monthly expiry (third Friday, or the Saturday after it) with >= min_dte calendar days."""
    min_dte: int = 35


@dataclass(frozen=True)
class NearestExpiry:
    """Nearest listed expiry with >= min_dte calendar days, whatever the store lists (weeklies, quarter-ends)."""
    min_dte: int = 35


@dataclass(frozen=True)
class FromSchedule:
    """Use the expiry listed by the RollDates schedule."""


@dataclass(frozen=True)
class TenorRule:
    """fn(signal_row) -> TargetDTE | NearestMonthly | NearestExpiry | FromSchedule, evaluated at each roll."""
    fn: Callable


# ---- sizing -----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Contracts:
    n: float = 1.0


@dataclass(frozen=True)
class Premium:
    """Scale quantities so the entry premium is frac x notional (notional = 100 x spot)."""
    frac: float


@dataclass(frozen=True)
class Vega:
    """Scale quantities so the entry book vega ($ per vol point, vendor vega x 100 x qty) is frac x notional."""
    frac: float


@dataclass(frozen=True)
class Delta:
    """Scale quantities so the entry book |delta| (vendor delta x qty, shares per share of notional) is frac: frac=1
    holds the dollar delta of the notional in the underlying (e.g. $100k of SPY on a $100k account)."""
    frac: float = 1.0


@dataclass(frozen=True)
class Budget:
    """fn(ts, signal_row, notional) -> $ premium to spend at the roll."""
    fn: Callable


# ---- hedge and costs --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Hedge:
    mode: Literal["none", "daily", "intraday"] = "none"
    delta: Literal["chain", "bs", "minvar"] = "chain"


@dataclass(frozen=True)
class Costs:
    """Options fill at mid -/+ spread_frac x spread, plus per_contract $; stock pays half the spot spread (if
    stock_half_spread) plus stock_per_share $."""
    spread_frac: float = 0.25
    per_contract: float = 0.65
    stock_per_share: float = 0.0035
    stock_half_spread: bool = True


# ---- strategy ---------------------------------------------------------------------------------------------------
_LIB = ("site-packages", "dist-packages", sysconfig.get_paths()["stdlib"])


def _code_names(co) -> set:
    names = set(co.co_names)
    for c in co.co_consts:
        if inspect.iscode(c):
            names |= _code_names(c)
    return names


def _fn_canon(x, seen: set) -> dict:
    """A callable's identity: qualname, source hash and, for user code, the values it reads from its closure and
    module globals (recursively, cycle-guarded). Library code (stdlib, site-packages) is versioned by the
    environment and is not descended into."""
    if isinstance(x, functools.partial):
        return {"__partial__": _canon(x.func, seen), "args": _canon(list(x.args), seen),
                "kw": _canon(dict(x.keywords), seen)}
    if inspect.isclass(x):
        return {"__class__": f"{x.__module__}.{x.__qualname__}"}
    try:
        src = inspect.getsource(x)
    except (OSError, TypeError):
        src = repr(x) if " at 0x" not in repr(x) else type(x).__qualname__
    out = {"__fn__": getattr(x, "__qualname__", type(x).__qualname__), "src": hashlib.sha256(src.encode()).hexdigest()}
    code = getattr(x, "__code__", None)
    if code is None or id(x) in seen:
        return out
    try:
        if any(t and t in inspect.getfile(x) for t in _LIB):
            return out
    except TypeError:
        return out
    seen.add(id(x))
    env = {}
    for name, cell in zip(code.co_freevars, x.__closure__ or ()):
        try:
            env[name] = cell.cell_contents
        except ValueError:
            env[name] = "<empty cell>"
    g = getattr(x, "__globals__", {})
    for name in sorted(_code_names(code)):
        if name in g and name not in env:
            env[name] = g[name]
    out["env"] = {k: ({"__module__": v.__name__} if inspect.ismodule(v) else _canon(v, seen))
                  for k, v in sorted(env.items())}
    return out


def _canon(x, seen: set | None = None):
    """JSON-able, process-independent canonical form used for config hashes."""
    seen = set() if seen is None else seen
    if is_dataclass(x) and not isinstance(x, type):
        return {"__type__": type(x).__name__, **{f.name: _canon(getattr(x, f.name), seen) for f in fields(x)
                                                 if not (f.metadata.get("canon_omit_default")
                                                         and getattr(x, f.name) == f.default)}}
    if isinstance(x, pd.DataFrame):
        return {"__frame__": hashlib.sha256(pd.util.hash_pandas_object(x, index=True).values.tobytes()
                                            + ",".join(map(str, x.columns)).encode()).hexdigest()}
    if isinstance(x, np.ndarray):
        return {"__array__": hashlib.sha256(np.ascontiguousarray(x).tobytes() + str(x.dtype).encode()
                                            + str(x.shape).encode()).hexdigest()}
    if callable(x):
        return _fn_canon(x, seen)
    if isinstance(x, dict):
        return {str(k): _canon(v, seen) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple, set, frozenset)):
        v = [_canon(v, seen) for v in x]
        return sorted(v, key=lambda e: json.dumps(e, sort_keys=True, default=str)) if isinstance(x, (set, frozenset)) else v
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool, type(None))):
        return x
    r = repr(x)
    return {"__obj__": type(x).__qualname__} if " at 0x" in r else r

@dataclass(frozen=True)
class Strategy:
    underlying: str
    schedule: Monthly | RollDates | Daily
    legs: tuple[Leg, ...]
    tenor: TargetDTE | NearestMonthly | NearestExpiry | FromSchedule | TenorRule
    sizing: Contracts | Premium | Vega | Delta | Budget = Contracts()
    rules: tuple = ()
    hedge: Hedge = Hedge()
    costs: Costs = Costs()
    signals: pd.DataFrame | dict = field(default_factory=dict)
    hooks: dict = field(default_factory=dict)
    max_stale: int = 5   # calendar steps a held leg may be marked on a carried quote before the run is flagged
    leg_rule: Callable | None = None  # fn(signal_row) -> tuple[Leg, ...]: the structure to open at each roll
    # expiry settlement spot: "snapshot" = spot at the last snapshot on or before expiry; "close" = the market's
    # official close that day (SPY options settle on the 16:00 close) - use it for 0DTE / intraday clocks
    settle: Literal["snapshot", "close"] = field(default="snapshot", metadata={"canon_omit_default": True})

    def __post_init__(self):
        object.__setattr__(self, "legs", tuple(self.legs))
        object.__setattr__(self, "rules", tuple(self.rules))
        if isinstance(self.tenor, FromSchedule) and not (isinstance(self.schedule, RollDates) and self.schedule.expiries):
            raise ValueError("FromSchedule tenor needs a RollDates schedule with expiries")
        check_gamma_neutral(self.legs)

    def config_hash(self) -> str:
        return self._config_hash

    @cached_property
    def _config_hash(self) -> str:
        blob = json.dumps(_canon(self), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @cached_property
    def selector_key(self) -> str:
        """canonical JSON of everything that decides which contracts are held when (quantities excluded)"""
        legs = [(l.type, l.delta, l.moneyness, l.strike) for l in self.legs]
        return json.dumps(_canon(dict(legs=legs, schedule=self.schedule, tenor=self.tenor, costs=self.costs)),
                          sort_keys=True, default=str)

    def is_static(self) -> bool:
        """No path-dependent rules or hooks, fixed contract sizing, numeric quantities, no signal-driven tenor, and
        a chain-delta hedge (the fast path aggregates vendor deltas only)."""
        passive = (MinResetGap, NoResetBelowDTE)
        return (all(isinstance(r, passive) for r in self.rules) and not self.hooks
                and isinstance(self.sizing, Contracts) and not isinstance(self.tenor, TenorRule)
                and all(not isinstance(l.qty, str) and not l.gamma_match for l in self.legs)
                and not any(isinstance(r, KeepIf) for r in self.rules)
                and self.hedge.delta == "chain" and self.leg_rule is None
                and self.settle == "snapshot")  # close settlement runs on the loop (fast-path cache keys exclude it)
