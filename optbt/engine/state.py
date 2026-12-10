"""Open position state."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from optbt.data.store import ContractSeries


@dataclass
class LegPos:
    type: str
    strike: float
    expiry: str
    qty: float
    target: float | None          # entry delta target (None when selected by strike / moneyness)
    series: ContractSeries
    spec_i: int                   # index of the Leg in Strategy.legs
    exercised: bool = False       # closed at intrinsic before an ex-dividend date (American call)

    def mark(self, i: int) -> float:
        k = self.series.at(i)
        return float(self.series.mid[k]) if k >= 0 else np.nan

    def field(self, name: str, i: int) -> float:
        k = self.series.at(i)
        return float(getattr(self.series, name)[k]) if k >= 0 else np.nan


@dataclass
class Book:
    legs: list[LegPos]
    expiry: str
    i_open: int
    i_expiry: int                 # last calendar position on or before expiry
    notional: float
    entry_val: float = 0.0
    settled: bool = False
    exp_n: int = 0                # expiry as a day number (datetime64[D])
    meta: dict = field(default_factory=dict)

    def value(self, i: int) -> float:
        if self.settled:
            return 0.0
        v = 0.0
        for p in self.legs:
            if not p.exercised:
                v += p.qty * 100.0 * p.mark(i)
        return v
