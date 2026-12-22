"""Market conditions known before the open of a session, for entry filters.

Every value for session d comes from closes dated strictly before d. Built-in series: MARKET/indicators.csv (Date, SPX, VIX, VIX3M closes).
Your own: MARKET/signals/<name>.csv with columns date,value (or date,riskOff: 1 = risk-off) -> variable "file:<name>"; a value counts from the session after its date and
expires after 35 calendar days. No value = no trade."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optbt.structures.spec import FILTERS, StructureError

STALE, STALE_FILE = 7, 35


class MarketData:
    def __init__(self, folder):
        self.dir, self._c = Path(folder), {}
        f = self.dir / "indicators.csv"
        self.x = pd.read_csv(f, parse_dates=["Date"]).set_index("Date").sort_index() if f.exists() else None

    def files(self):
        d = self.dir / "signals"
        return sorted(p.stem for p in d.glob("*.csv")) if d.exists() else []

    def available(self):
        return ([k for k in FILTERS] if self.x is not None else []) + ["file:" + n for n in self.files()]

    def series(self, var, n=0) -> pd.Series:
        """values by the date of the close they use"""
        k = (var, n)
        if k in self._c:
            return self._c[k]
        if var.startswith("file:"):
            f = self.dir / "signals" / (Path(var[5:]).name + ".csv")
            if not f.exists():
                raise StructureError("filters", f"no signal file {f.name} in the signals folder")
            s = pd.read_csv(f)
            s.columns = [c.strip().lower() for c in s.columns]
            if "value" not in s and "riskoff" in s:                         # regime history as exported by Meridium
                s["value"] = s.riskoff.astype(str).str.lower().eq("true").astype(float)
            if not {"date", "value"} <= set(s.columns):
                raise StructureError("filters", f"{f.name} needs the columns date and value")
            s = pd.Series(pd.to_numeric(s.value).to_numpy(), pd.to_datetime(s.date)).sort_index()
            if s.index.duplicated().any():
                raise StructureError("filters", f"{f.name} has the same date twice")
        else:
            if self.x is None:
                raise StructureError("filters", "market filters need indicators.csv in the market folder")
            p, v = self.x.SPX, self.x.VIX
            rv = lambda m: np.log(p).diff().rolling(m).std() * 252 ** .5 * 100
            s = {"vix": lambda: v, "vix_rank": lambda: v.rolling(252).rank(pct=True) * 100, "vix_ts": lambda: v / self.x.VIX3M, "rv": lambda: rv(n),
                 "vix_rv": lambda: v - rv(n), "trend": lambda: (p / p.rolling(n).mean() - 1) * 100, "ret": lambda: p.pct_change(n) * 100,
                 "dd": lambda: (p / p.rolling(252, min_periods=20).max() - 1) * 100}[var]()
        self._c[k] = s = s.dropna()
        return s

    def value(self, var, day, n=0) -> float:
        n = int(n or FILTERS.get(var, dict(n=0)).get("n") or 0)
        s = self.series(var, n)
        i = s.index.searchsorted(pd.Timestamp(day)) - 1                     # last date strictly before the session
        if i < 0 or (pd.Timestamp(day) - s.index[i]).days > (STALE_FILE if var.startswith("file:") else STALE):
            return np.nan
        return float(s.iloc[i])

    def passes(self, rules, day) -> str | None:
        """None when every rule holds, else the reason"""
        for r in rules:
            x = self.value(r.var, day, r.n)
            if x != x:
                return f"filter: no value for {r.var}"
            if not (x > r.value if r.op == ">" else x < r.value):
                return f"filter: {r.var} {r.op} {r.value:g}"
        return None
