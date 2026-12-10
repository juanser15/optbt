"""Built-in rule blocks for path-dependent behaviour (evaluated by optbt.engine.triggers)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class DeltaTrigger:
    """Fire when a long put's |vendor delta| >= |its entry target| + add.
    Only puts whose |target| <= max_target_abs are watched (None = all long puts)."""
    add: float = 0.25
    max_target_abs: float | None = 0.15
    restrike: bool = True


@dataclass(frozen=True)
class GainTrigger:
    """Fire when book value >= mult x book value at entry (gain since entry >= (mult-1) x entry debit)."""
    mult: float = 4.0
    restrike: bool = True


@dataclass(frozen=True)
class VolTrigger:
    """Fire when signals[signal] > above and book value >= min_gain_mult x entry value."""
    signal: str = "term"
    above: float = 1.05
    min_gain_mult: float = 2.0
    restrike: bool = True


@dataclass(frozen=True)
class KeepIf:
    """At a scheduled roll, keep the open position (no trade) if fn(signal_row) is true and DTE >= min_dte."""
    fn: Callable
    min_dte: int = 40


@dataclass(frozen=True)
class MinResetGap:
    """No trigger within `days` calendar days of the previous reset."""
    days: int = 7


@dataclass(frozen=True)
class NoResetBelowDTE:
    """No trigger once the position's expiry is fewer than `days` calendar days away."""
    days: int = 10


TRIGGERS = (DeltaTrigger, GainTrigger, VolTrigger)
