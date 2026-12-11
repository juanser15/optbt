"""Risk-free rate sources. Continuous annual rate; only observations dated before the snapshot day are used."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from optbt.data.manifest import file_sha256
from optbt.data.sources import register


@register("rate", "constant")
class ConstantRate:
    def __init__(self, value: float):
        self.value = float(value)

    def rate(self, day) -> float:
        return self.value

    def asof(self, day) -> pd.Timestamp:
        return pd.Timestamp(day).normalize()

    def describe(self) -> dict:
        return dict(source=self.source_name, value=self.value)


@register("rate", "series_file")
class SeriesFile:
    """Daily yield series (e.g. FRED DTB3 exported to CSV). units: 'percent' or 'decimal', annual simple yield;
    converted to continuous with ln(1 + y)."""

    def __init__(self, path: str, date_col: str = "date", value_col: str = "value",
                 units: Literal["percent", "decimal"] = "percent"):
        df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
        v = pd.to_numeric(df[value_col], errors="coerce") / (100.0 if units == "percent" else 1.0)
        self.s = pd.Series(v.values, index=pd.to_datetime(df[date_col])).dropna().sort_index()
        self._desc = dict(source=self.source_name, path=str(path), sha256=file_sha256(str(path)), units=units)

    def _last(self, day) -> pd.Series:
        s = self.s[self.s.index < pd.Timestamp(day).normalize()]
        if s.empty:
            raise ValueError(f"no rate observation before {pd.Timestamp(day).date()}")
        return s

    def rate(self, day) -> float:
        return float(np.log1p(self._last(day).iloc[-1]))

    def asof(self, day) -> pd.Timestamp:
        return self._last(day).index[-1]

    def describe(self) -> dict:
        return dict(self._desc)


def _div_series(path: str) -> pd.Series:
    j = json.loads(Path(path).read_text())
    return pd.Series({pd.Timestamp(d["ex_date"]): float(d["amount"]) for d in j["dividends"]}).sort_index()


@register("rate", "tbill_etf")
class TBillETF:
    """Trailing total return of a 1-3 month T-bill ETF over `window` trading days (closes before the day)."""

    def __init__(self, prices: str, dividends: str, window: int = 21, date_col: str = "datetime",
                 close_col: str = "close"):
        b = pd.read_csv(prices, parse_dates=[date_col]).set_index(date_col).sort_index()
        self.px, self.divs, self.window = b[close_col].astype("float64"), _div_series(dividends), int(window)
        self._desc = dict(source=self.source_name, prices=str(prices), dividends=str(dividends), window=self.window,
                          sha256={"prices": file_sha256(str(prices)), "dividends": file_sha256(str(dividends))})

    def _win(self, day) -> pd.Series:
        b = self.px[self.px.index < pd.Timestamp(day).normalize()]
        if len(b) < self.window + 1:
            raise ValueError(f"need {self.window + 1} T-bill ETF closes before {pd.Timestamp(day).date()}, have {len(b)}")
        return b.iloc[-(self.window + 1):]

    def rate(self, day) -> float:
        b = self._win(day)
        px = b.values
        dv = self.divs.reindex(b.index).fillna(0.0).values  # ex-date cash added back on its ex-date
        tr = np.cumprod(np.r_[1.0, (px[1:] + dv[1:]) / px[:-1]])
        return float(np.log(tr[-1]) / ((b.index[-1] - b.index[0]).days / 365.0))

    def asof(self, day) -> pd.Timestamp:
        return self._win(day).index[-1]

    def describe(self) -> dict:
        return dict(self._desc)
