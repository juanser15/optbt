"""Dividend sources -> continuous yield q per (ts, expiry), from information known before the snapshot day."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.data.manifest import file_sha256
from optbt.data.sources import register
from optbt.data.sources.rates import _div_series

YEAR_SEC = 365 * 86400


@register("dividends", "none")
class NoDividends:
    def __init__(self):
        pass

    def q(self, ts, expiry, S, T, r) -> np.ndarray:
        return np.zeros(len(S))

    def describe(self, day=None) -> dict:
        return dict(source=self.source_name)


@register("dividends", "constant_yield")
class ConstantYield:
    def __init__(self, value: float):
        self.value = float(value)

    def q(self, ts, expiry, S, T, r) -> np.ndarray:
        return np.full(len(S), self.value)

    def describe(self, day=None) -> dict:
        return dict(source=self.source_name, value=self.value)


def _third_friday(y: int, m: int) -> pd.Timestamp:
    d = pd.Timestamp(y, m, 1)
    return d + pd.Timedelta(f"{(4 - d.weekday()) % 7 + 14}D")


@register("dividends", "exdate_history")
class ExDateHistory:
    """Discrete dividends forecast from the ex-date history known before the day: quarterly, on the third Friday of
    `months`, each quarter's amount = same quarter one year earlier (else the last known). JSON: {"dividends":
    [{"ex_date", "amount"}]}. q = -ln(1 - PV(divs with ex-date <= expiry) / S) / T."""

    def __init__(self, path: str, months: tuple[int, ...] = (3, 6, 9, 12)):
        self.divs, self.months, self.path = _div_series(path), tuple(months), str(path)
        self._desc = dict(source=self.source_name, path=str(path), sha256=file_sha256(str(path)),
                          projection="third_friday_same_quarter_last_year")

    def forecast(self, asof, until) -> list[tuple[pd.Timestamp, float]]:
        asof = pd.Timestamp(asof).normalize()
        known = self.divs[self.divs.index < asof]
        if known.empty:
            raise ValueError(f"no dividend history before {asof.date()}")
        out, y = [], asof.year
        while True:
            for m in self.months:
                ex = _third_friday(y, m)
                if ex >= pd.Timestamp(until):
                    return out
                if ex > asof:
                    prior = known[(known.index.year == y - 1) & (known.index.month == m)]
                    out.append((ex, float(prior.iloc[-1] if len(prior) else known.iloc[-1])))
            y += 1

    def q(self, ts, expiry, S, T, r) -> np.ndarray:
        ts = pd.Series(pd.DatetimeIndex(ts))
        exp = pd.to_datetime(pd.Series(expiry)).values
        day = ts.min().normalize()
        pv = np.zeros(len(ts))
        for ex, amt in self.forecast(day, pd.Timestamp(exp.max()) + pd.Timedelta("1D")):
            t_ex = (ex - ts).dt.total_seconds().values / YEAR_SEC
            pv += np.where(ex <= exp, amt * np.exp(-r * np.maximum(t_ex, 0.0)), 0.0)
        return -np.log1p(-pv / S) / T

    def describe(self, day=None) -> dict:
        d = dict(self._desc)
        if day is not None:
            d["forecast"] = [(str(e.date()), a) for e, a in self.forecast(day, pd.Timestamp(day) + pd.Timedelta("800D"))]
        return d
