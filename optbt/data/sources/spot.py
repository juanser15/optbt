"""Underlying price sources. Point in time: the value at snapshot t uses only prices formed before t."""
from __future__ import annotations

from typing import Literal

import pandas as pd

from optbt.data.manifest import file_sha256
from optbt.data.sources import register


def _read(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


@register("spot", "bars_file")
class BarsFile:
    """CSV/Parquet of bars. label='start': a bar stamped t covers [t, t+interval) and its close is known at
    t+interval; label='end': stamped at the end. tz: timezone of naive timestamps in the file (converted to ET)."""

    def __init__(self, path: str, ts_col: str = "datetime", close_col: str = "close",
                 label: Literal["start", "end"] = "start", interval: str = "1min", tz: str | None = None,
                 tag: str = "ext_1m_bar_close", max_age: str = "0min"):
        df = _read(path)
        ts = pd.to_datetime(df[ts_col])
        if tz is not None:
            ts = ts.dt.tz_localize(tz) if ts.dt.tz is None else ts
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
        if label == "start":
            ts = ts + pd.Timedelta(interval)
        s = pd.Series(df[close_col].astype("float64").values, index=pd.DatetimeIndex(ts), name="spot").sort_index()
        if not s.index.is_unique:
            raise ValueError(f"duplicate bar timestamps in {path}")
        self.close_at_end, self.path, self.tag = s, str(path), tag
        self.max_age = pd.Timedelta(max_age)
        self._desc = dict(source=self.source_name, path=str(path), sha256=file_sha256(str(path)), label=label,
                          interval=interval, tag=tag, max_age=max_age)

    def at(self, grid: pd.DatetimeIndex) -> pd.Series:
        """Close of the last bar ending at or before each grid time, at most max_age old (default: exact match).
        Used e.g. on half days, when the stock closes at 13:00 and options trade until 13:15."""
        if self.max_age <= pd.Timedelta(0):
            s = self.close_at_end.reindex(grid)
            s.index = grid
            return s
        g = pd.DataFrame({"t": grid})
        b = pd.DataFrame({"t": self.close_at_end.index, "v": self.close_at_end.values})
        m = pd.merge_asof(g, b, on="t", direction="backward", tolerance=self.max_age)
        return pd.Series(m.v.values, index=grid, name="spot")

    def describe(self) -> dict:
        return dict(self._desc)
