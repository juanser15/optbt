"""Mode A: daily trade-bar execution (Databento OPRA ohlcv-1d).

OPRA ohlcv-1d is per venue (publisher), with no time of the last trade: there is no consolidated close. This module
reduces venue bars to one reference price per contract-day (median of venue closes, labelled) and fills orders
causally:

* the bar for day t is available only after day t's close (event 00:00 UTC stamp = the session date, not the time
  it became known);
* a decision taken with information up to day t is filled at the reference price of the first bar strictly after t
  for that contract (``max_wait`` sessions, else no fill), plus an explicit cost.

The reference price is a trade-bar price, not a quote: it is never presented as bid/ask and results must be labelled
``execution_mode="A_daily_trade_bar"``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EXECUTION_MODE = "A_daily_trade_bar"
PRICE_BASIS = "venue_median_close"


def consolidate(bars: pd.DataFrame) -> pd.DataFrame:
    """Venue bars -> one row per (day, expiry, type, strike) with ref close, venue range, total volume, venues.

    Input columns: ts_event (UTC session stamp), symbol (OSI 21 chars), publisher_id, close, volume."""
    b = bars.copy()
    s = b["symbol"].str
    b["day"] = b["ts_event"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    b["expiry"] = pd.to_datetime("20" + s[6:12], format="%Y%m%d")
    b["type"] = s[12]
    b["strike"] = s[13:].astype(int) / 1000.0
    b["root"] = s[:6].str.strip()
    if b["close"].isna().any() or (b["close"] < 0).any():
        raise ValueError("ohlcv-1d close has NaN or negative values")
    g = b.groupby(["day", "root", "expiry", "type", "strike"], sort=True)
    out = g.agg(ref=("close", "median"), lo=("close", "min"), hi=("close", "max"), volume=("volume", "sum"),
                venues=("publisher_id", "nunique")).reset_index()
    out["price_basis"] = PRICE_BASIS
    return out


@dataclass(frozen=True)
class BarCosts:
    per_contract: float = 0.65   # $ commission per contract
    slip_frac: float = 0.05      # adverse fraction of the reference price
    min_slip: float = 0.01       # $ per share floor (one tick)


@dataclass(frozen=True)
class Fill:
    key: tuple
    decision_day: pd.Timestamp
    fill_day: pd.Timestamp
    qty: float
    ref: float
    price: float     # $ per share, cost-adjusted
    fee: float       # $ total commission


class BarExecution:
    def __init__(self, cbars: pd.DataFrame, costs: BarCosts = BarCosts(), max_wait: int = 3):
        self.costs, self.max_wait = costs, max_wait
        self.days = pd.DatetimeIndex(sorted(cbars["day"].unique()))
        self._by = {k: g.set_index("day")["ref"].sort_index() for k, g in
                    cbars.groupby(["expiry", "type", "strike"])}

    def known(self, day) -> pd.DatetimeIndex:
        """Sessions whose bars are known after day's close (<= day)."""
        return self.days[self.days <= pd.Timestamp(day)]

    def fill(self, key: tuple, decision_day, qty: float) -> Fill | None:
        """First bar of `key` strictly after the decision day, within max_wait sessions; None if it never trades."""
        d = pd.Timestamp(decision_day)
        ser = self._by.get(key)
        later = self.days[self.days > d][: self.max_wait]
        if ser is None or len(later) == 0:
            return None
        hit = ser.index.intersection(later)
        if len(hit) == 0:
            return None
        fd = hit[0]
        ref = float(ser.loc[fd])
        slip = max(self.costs.slip_frac * ref, self.costs.min_slip)
        px = ref + slip if qty > 0 else max(ref - slip, 0.0)
        return Fill(key, d, fd, qty, ref, px, abs(qty) * self.costs.per_contract)

    def mark(self, key: tuple, day) -> float:
        """Last known reference price on or before day (marking only, never a fill); NaN if none."""
        ser = self._by.get(key)
        if ser is None:
            return np.nan
        ser = ser.loc[: pd.Timestamp(day)]
        return float(ser.iloc[-1]) if len(ser) else np.nan
