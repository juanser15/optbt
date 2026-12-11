"""Option quote sources (chain kind). load(day) returns normalised (defs, quotes):

defs:   instrument_id int64, root, expiry 'YYYY-MM-DD', type 'C'/'P', strike float $, multiplier float
quotes: ts naive America/New_York (time at which the quote state is observed), instrument_id, bid, ask ($/share,
        NaN when a side is empty), bid_sz, ask_sz
"""
from __future__ import annotations

import glob
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from optbt.data.manifest import file_sha256
from optbt.data.sources import register


def _fmt(template: str, day: pd.Timestamp) -> str:
    return template.format(date=day) if "{" in template else template


def _days_from(template: str) -> list[pd.Timestamp]:
    if "{" in template:
        files = glob.glob(re.sub(r"\{date[^}]*\}", "*", template))
    else:
        files = [template]
    out = set()
    for f in files:
        m = re.search(r"(20\d{2})-?(\d{2})-?(\d{2})", Path(f).name)
        if m:
            out.add(pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}"))
    return sorted(out)


@register("chain", "databento_parquet")
class DatabentoParquet:
    """Meridium-style Parquet of Databento OPRA definition + cbbo-1m. Paths may be templates: '.../{date:%Y%m%d}...'."""

    def __init__(self, underlying: str, definition: str, cbbo: str, meta: dict | None = None):
        self.underlying, self.definition, self.cbbo, self.meta = underlying, definition, cbbo, meta or {}

    def days(self) -> list[pd.Timestamp]:
        return _days_from(self.cbbo)

    def _paths(self, day):
        return _fmt(self.definition, pd.Timestamp(day)), _fmt(self.cbbo, pd.Timestamp(day))

    def load(self, day):
        from optbt.data.adapters.databento import read_cbbo, read_definitions
        d_p, q_p = self._paths(day)
        defs = read_definitions(d_p, self.underlying)
        q = read_cbbo(q_p, defs.instrument_id.values)
        q = q[q.ts.dt.normalize() == pd.Timestamp(day).normalize()].reset_index(drop=True)
        return defs, q

    def describe(self, day) -> dict:
        d_p, q_p = self._paths(day)
        return dict(source=self.source_name, definition=d_p, cbbo=q_p,
                    sha256={"definition": file_sha256(d_p), "cbbo": file_sha256(q_p)}, **self.meta)


@register("chain", "databento_dbn")
class DatabentoDBN(DatabentoParquet):
    """Raw Databento DBN (.dbn.zst) definition + cbbo-1m. The underlying is extracted once into cache_dir (a local
    derived cache); the raw files are only read."""

    def __init__(self, underlying: str, definition: str, cbbo: str, cache_dir: str, meta: dict | None = None):
        super().__init__(underlying, definition, cbbo, meta)
        self.cache_dir = cache_dir

    def _paths(self, day):
        from optbt.data.adapters.databento import extract_dbn
        raw_d, raw_q = _fmt(self.definition, pd.Timestamp(day)), _fmt(self.cbbo, pd.Timestamp(day))
        stem = Path(raw_d).name.split(".")[0]
        d_p = Path(self.cache_dir) / f"{stem}.{self.underlying}.definition.parquet"
        q_p = Path(self.cache_dir) / f"{stem}.{self.underlying}.cbbo-1m.parquet"
        if not (d_p.exists() and q_p.exists()):
            extract_dbn(raw_d, raw_q, self.underlying, self.cache_dir)
        return str(d_p), str(q_p)

    def describe(self, day) -> dict:
        d = super().describe(day)
        raw_d, raw_q = _fmt(self.definition, pd.Timestamp(day)), _fmt(self.cbbo, pd.Timestamp(day))
        d["raw"] = {"definition": raw_d, "cbbo": raw_q}
        if Path(raw_q).exists():
            d["raw_sha256"] = {"definition": file_sha256(raw_d), "cbbo": file_sha256(raw_q)}
        return d


@register("chain", "tabular_quotes")
class TabularQuotes:
    """Any vendor as a flat CSV/Parquet table, one row per contract per quote time. `columns` maps canonical names
    (ts, root, expiry, type, strike, bid, ask, bid_sz, ask_sz) to the file's names; missing root -> underlying.
    ts_label='end': the row's time is when the state is observed; 'start': the row describes the interval that
    begins at its time, observed at time + interval. tz: timezone of naive times in the file. price_scale multiplies
    prices (e.g. 1e-4 for prices in hundredths of a cent)."""

    CANON = ("ts", "root", "expiry", "type", "strike", "bid", "ask", "bid_sz", "ask_sz")

    def __init__(self, underlying: str, path: str, columns: dict | None = None,
                 ts_label: Literal["end", "start"] = "end", interval: str = "1min", tz: str | None = None,
                 price_scale: float = 1.0, multiplier: float = 100.0, meta: dict | None = None):
        self.underlying, self.path, self.map = underlying, path, dict(columns or {})
        self.ts_label, self.interval, self.tz = ts_label, interval, tz
        self.price_scale, self.multiplier, self.meta = float(price_scale), float(multiplier), meta or {}

    def days(self) -> list[pd.Timestamp]:
        if "{" in self.path:
            return _days_from(self.path)
        ts = self._frame(self.path).ts
        return sorted(pd.DatetimeIndex(ts.dt.normalize().unique()))

    def _frame(self, p: str) -> pd.DataFrame:
        raw = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
        cols = {c: self.map.get(c, c) for c in self.CANON}
        df = pd.DataFrame({c: raw[v] for c, v in cols.items() if v in raw.columns})
        if "root" not in df:
            df["root"] = self.underlying
        for c in ("bid_sz", "ask_sz"):
            if c not in df:
                df[c] = 0
        missing = [c for c in self.CANON if c not in df]
        if missing:
            raise KeyError(f"{p}: columns not found for {missing}; map them with `columns`")
        ts = pd.to_datetime(df.ts)
        if self.tz is not None and ts.dt.tz is None:
            ts = ts.dt.tz_localize(self.tz)
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
        if self.ts_label == "start":
            ts = ts + pd.Timedelta(self.interval)
        df["ts"] = ts
        return df

    def load(self, day):
        day = pd.Timestamp(day).normalize()
        df = self._frame(_fmt(self.path, day))
        df = df[(df.ts.dt.normalize() == day) & (df.root.astype(str) == self.underlying)].copy()
        df["expiry"] = pd.to_datetime(df.expiry).dt.strftime("%Y-%m-%d")
        df["type"] = df.type.astype(str).str.upper().str[0]
        df["strike"] = df.strike.astype("float64")
        keys = df[["root", "expiry", "type", "strike"]].drop_duplicates().sort_values(["expiry", "type", "strike"])
        keys = keys.reset_index(drop=True)
        keys["instrument_id"] = np.arange(len(keys), dtype=np.int64)
        keys["multiplier"] = self.multiplier
        q = df.merge(keys, on=["root", "expiry", "type", "strike"], how="left", validate="many_to_one")
        quotes = pd.DataFrame({"ts": q.ts.values, "instrument_id": q.instrument_id.values.astype(np.int64),
                               "bid": q.bid.astype("float64").values * self.price_scale,
                               "ask": q.ask.astype("float64").values * self.price_scale,
                               "bid_sz": q.bid_sz.fillna(0).astype(np.int64).values,
                               "ask_sz": q.ask_sz.fillna(0).astype(np.int64).values})
        quotes["bid"], quotes["ask"] = quotes.bid.round(6), quotes.ask.round(6)
        quotes = quotes.sort_values(["ts", "instrument_id"], kind="stable").reset_index(drop=True)
        if quotes.duplicated(["ts", "instrument_id"]).any():
            raise ValueError(f"{self.path}: duplicate (ts, contract) rows")
        return keys[["instrument_id", "root", "expiry", "type", "strike", "multiplier"]], quotes

    def describe(self, day) -> dict:
        p = _fmt(self.path, pd.Timestamp(day))
        return dict(source=self.source_name, path=p, sha256=file_sha256(p), columns=self.map,
                    ts_label=self.ts_label, **self.meta)


@register("chain", "cboe")
class Cboe:
    """CBOE option-chain files with vendor IV and greeks: passed through the existing CBOE adapter unchanged."""
    priced = True

    def __init__(self, files: list[str], underlying: str = "SPY", dedupe: str = "clean", years: list[int] | None = None):
        self.files, self.underlying, self.dedupe, self.years = list(files), underlying, dedupe, years

    def ingest(self, out_root: str, clock: str) -> list[dict]:
        from optbt.data.adapters.cboe import ingest_cboe
        return ingest_cboe(self.files, out_root, underlying=self.underlying, clock=clock, years=self.years,
                           dedupe=self.dedupe)

    def describe(self, day=None) -> dict:
        return dict(source=self.source_name, files=self.files)
