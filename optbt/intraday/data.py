"""One session of one root as dense (contract x minute) quote arrays.

Minute m is the END of the minute: m = 1 is 09:31 ET, m = 390 is 16:00. Column m of every array holds the last quote
stamped at or before m, and `age[c, m]` the minutes since it was stamped, so nothing at m knows about m + 1."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CLOSE_M = 390
HALF_DAYS = {"2025-11-28", "2025-12-24", "2026-11-27", "2026-12-24"}


def close_minute(day) -> int:
    return 210 if str(pd.Timestamp(day).date()) in HALF_DAYS else CLOSE_M


@dataclass
class Session:
    root: str
    day: pd.Timestamp
    contracts: pd.DataFrame   # expiry, dte, type, strike; row number = contract index
    bid: np.ndarray           # (n, M + 1), 0 = no bid
    ask: np.ndarray           # 0 = no offer
    bsz: np.ndarray
    asz: np.ndarray
    age: np.ndarray           # minutes since the quote was stamped; 9999 before the first
    F: dict                   # dte -> (M + 1,) parity forward, NaN before the first
    F_age: dict               # dte -> (M + 1,) minutes since the forward was last computed
    settle: float             # official close, known only after the session: used for expiry settlement
    end: int                  # last minute of the session


def _ffill(a: np.ndarray, has: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """forward fill along axis 1 where `has`; returns (index of last valid column or -1, has any)"""
    ix = np.where(has, np.arange(a.shape[1]), -1)
    return np.maximum.accumulate(ix, axis=1)


def build_session(root, day, contracts, quotes, fwd, settle, max_dte=0, end=None) -> Session:
    end = close_minute(day) if end is None else end
    c = contracts[contracts.dte <= max_dte].reset_index(drop=True)
    pos = pd.Series(np.arange(len(c)), index=c.cid)
    q = quotes[quotes.cid.isin(c.cid) & (quotes.m <= end)]
    i, m = pos.loc[q.cid].to_numpy(), q.m.to_numpy(int)
    M = end + 1
    has = np.zeros((len(c), M), bool)
    has[i, m] = True
    last = _ffill(has, has)
    out = []
    for col in ("bid", "ask", "bsz", "asz"):
        a = np.zeros((len(c), M), np.float64)
        a[i, m] = q[col].to_numpy()
        out.append(np.where(last >= 0, np.take_along_axis(a, np.maximum(last, 0), 1), 0.0))
    age = np.where(last >= 0, np.arange(M) - last, 9999)
    F, FA = {}, {}
    for d, g in fwd[fwd.dte <= max_dte].groupby("dte"):
        s = np.full(M, np.nan)
        g = g[g.m <= end]
        s[g.m.to_numpy(int)] = g.F.to_numpy()
        F[int(d)] = pd.Series(s).ffill().to_numpy()
        i_ = np.maximum.accumulate(np.where(np.isfinite(s), np.arange(M), -1))
        FA[int(d)] = np.where(i_ >= 0, np.arange(M) - i_, 9999)
    return Session(root, pd.Timestamp(day), c[["expiry", "dte", "type", "strike"]], *out, age, F, FA, float(settle), end)


def read_quotes(path, lo: int, hi: int) -> pd.DataFrame:
    """quotes of contracts lo..hi: cid, m, bid, ask, bsz, asz; undoes tools/pack_minutes.py (sizes are not kept: no size limit on fills)"""
    q = pd.read_parquet(path, filters=[("cid", ">=", int(lo)), ("cid", "<=", int(hi))])
    if "dm" not in q:
        return q
    g = q.groupby("cid", sort=False)
    m, b = g.dm.cumsum(), g.db.cumsum()
    return pd.DataFrame(dict(cid=q.cid, m=m.astype("int16"), bid=(b / 100).astype("float32"), ask=((b + q.w) / 100).astype("float32"), bsz=10 ** 6, asz=10 ** 6))


class MinuteStore:
    """Sessions under base/<ROOT>/{q,c,f}_YYYYMMDD.parquet; closes from market/<ROOT>.csv (SPX.csv for SPXW).

    base/RESERVED.json {"from": date} hides every later session unless open_reserved=True, so an exploratory run can
    not touch the final check by accident."""

    def __init__(self, base: str, market: str, open_reserved: bool = False):
        self.base, self.market = Path(base), Path(market)
        f = self.base / "RESERVED.json"
        self.reserved_from = pd.Timestamp(json.loads(f.read_text())["from"]) if f.exists() and not open_reserved else None
        self._close = {}

    def roots(self) -> list[str]:
        return sorted(p.name for p in self.base.iterdir() if p.is_dir() and any(p.glob("q_*.parquet")))

    def days(self, root: str) -> list[pd.Timestamp]:
        d = [pd.Timestamp(p.stem[2:]) for p in sorted((self.base / root).glob("q_*.parquet"))]
        return [x for x in d if self.reserved_from is None or x < self.reserved_from]

    def close(self, root: str) -> pd.Series:
        if root not in self._close:
            f = self.market / f"{'SPX' if root == 'SPXW' else root}.csv"
            self._close[root] = pd.read_csv(f, parse_dates=["Date"]).set_index("Date").Close
        return self._close[root]

    def session(self, root: str, day, max_dte: int = 0) -> Session:
        if self.reserved_from is not None and pd.Timestamp(day) >= self.reserved_from:
            raise PermissionError(f"{pd.Timestamp(day).date()} is reserved for the final check")
        s = pd.Timestamp(day).strftime("%Y%m%d")
        d = self.base / root
        c = pd.read_parquet(d / f"c_{s}.parquet")
        ids = c.cid[c.dte <= max_dte]
        if len(ids) == 0:
            raise KeyError(f"{root} {s}: no contracts with dte <= {max_dte}")
        q = read_quotes(d / f"q_{s}.parquet", ids.min(), ids.max())
        return build_session(root, day, c, q, pd.read_parquet(d / f"f_{s}.parquet"), self.close(root).loc[pd.Timestamp(day)],
                             max_dte)
