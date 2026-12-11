"""Databento OPRA.PILLAR (definition + cbbo-1m Parquet, Meridium Central OPRA lake) -> canonical chain partitions.

Independent of the CBOE adapter: same chain contract (optbt.data.contract), its own store root and manifest.

Conventions
- cbbo-1m ts_recv marks the END of the minute (first regular record 09:31 ET). Records are emitted only when the
  BBO or last trade changed, so a snapshot at t uses the last record at or before t (as-of), never after.
  quote_age_min records how old that record is.
- Prices are fixed-point int64 with scale 1e-9 (field metadata databento:fixed_price_scale = 1e9).
- Timestamps in the store are naive America/New_York, like the CBOE store.
- Spot is independent of the option quotes: close of the external 1-minute stock bar that ENDS at t (bars are labelled
  by minute start, so bar t-1min). No NBBO for the stock: spot_bid = spot_ask = that close (spot_source).
- r: continuously compounded, from the trailing total return of a 1-3 month T-bill ETF using closes strictly before
  the snapshot day (rate_source). q: continuous yield equivalent of forecast discrete dividends to each expiry; the
  forecast uses only dividends with ex-date before the snapshot day, projected to the third Friday of the quarter
  month with last year's same-quarter amount.
- IV: Black-Scholes-Merton (European) on the mid; NaN when bid is 0 or the mid is outside no-arbitrage bounds.
  SPY options are American: early exercise value is ignored (documented limitation).
- T = (expiry 16:00 ET - ts) / 365 days, as in the engine.
- Open interest is not in cbbo: oi is NA (never inferred). Statistics schema is a later adapter.
- Contract multiplier: OPRA definitions carry a null sentinel; standard OSI root == underlying -> 100 by OCC rule.
  Any other root (adjusted contracts) is dropped and counted, never re-mapped.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from optbt.data.contract import CHAIN_COLUMNS, validate_chain
from optbt.data.manifest import file_sha256, write_manifests, read_manifests  # noqa: F401  (re-export file_sha256)
from optbt.data import pipeline as _pl
from optbt.data.pipeline import (IV_SOURCE, asof_grid, parity_qa, snapshot_grid,  # noqa: F401  (re-export)
                                 _minute_of_day)

ADAPTER_VERSION = "databento-1"
PRICE_SCALE = 1e-9
PRICE_SCALE_INT = 1_000_000_000
TZ = "America/New_York"
SPOT_SOURCE = "ext_1m_bar_close"
RATE_SOURCE = "bil_tr21_cc"
RATE_WINDOW = 21  # trading days


# ---- definitions -----------------------------------------------------------------------------------------------
def read_definitions(path: str, underlying: str) -> pd.DataFrame:
    """instrument_id, raw_symbol, root, expiry (YYYY-MM-DD), type (C/P), strike ($), multiplier; standard root only.
    attrs['dropped_root'] counts definitions of `underlying` dropped for a non-standard OSI root."""
    cols = ["ts_recv", "instrument_id", "raw_symbol", "instrument_class", "expiration", "strike_price", "underlying"]
    t = pq.read_table(path, columns=cols)
    t = t.filter(pc.equal(t["underlying"], underlying))
    d = t.to_pandas()
    d = d.sort_values("ts_recv").drop_duplicates("instrument_id", keep="last")  # latest definition as of the file
    d["root"] = d.raw_symbol.str[:6].str.strip()
    dropped = int((d.root != underlying).sum())
    d = d[d.root == underlying].copy()
    d["expiry"] = pd.to_datetime(d.expiration, utc=True).dt.strftime("%Y-%m-%d")
    d["type"] = d.instrument_class.astype(str)
    d["strike"] = d.strike_price.astype("float64") * PRICE_SCALE
    osi = d.raw_symbol.str[-8:].astype(int) / 1000.0
    if not np.allclose(osi.values, d.strike.values, rtol=0, atol=1e-6):
        raise ValueError("strike_price disagrees with OSI symbol strike")
    if not d.type.isin(["C", "P"]).all():
        raise ValueError(f"unexpected instrument_class {sorted(set(d.type) - {'C', 'P'})}")
    d["multiplier"] = 100.0
    out = d[["instrument_id", "raw_symbol", "root", "expiry", "type", "strike", "multiplier"]].reset_index(drop=True)
    out.attrs["dropped_root"] = dropped
    return out


# ---- quotes ----------------------------------------------------------------------------------------------------
def read_cbbo(path: str, instrument_ids) -> pd.DataFrame:
    """ts (naive ET, end of minute), instrument_id, bid, ask ($/share, NaN when the side is empty), bid_sz, ask_sz.
    Filters by instrument_id inside the Parquet scan (row-group pushdown) before decoding prices."""
    cols = ["ts_recv", "instrument_id", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]
    dset = ds.dataset(path)
    t = dset.to_table(columns=cols, filter=pc.field("instrument_id").isin(np.asarray(instrument_ids, dtype=np.uint32)))
    for c in ("bid_px_00", "ask_px_00"):
        meta = dset.schema.field(c).metadata or {}
        scale = meta.get(b"databento:fixed_price_scale")
        if scale is not None and int(scale) != PRICE_SCALE_INT:
            raise ValueError(f"{c} fixed_price_scale {scale!r} != 1e9")
    q = pd.DataFrame({
        "ts": pd.DatetimeIndex(t["ts_recv"].to_numpy()).tz_localize("UTC").tz_convert(TZ).tz_localize(None)
        if t["ts_recv"].type.tz is None else
        pd.DatetimeIndex(t["ts_recv"].to_pandas()).tz_convert(TZ).tz_localize(None),
        "instrument_id": t["instrument_id"].to_numpy().astype(np.int64),
        "bid": t["bid_px_00"].to_numpy(zero_copy_only=False).astype("float64") * PRICE_SCALE,
        "ask": t["ask_px_00"].to_numpy(zero_copy_only=False).astype("float64") * PRICE_SCALE,
        "bid_sz": t["bid_sz_00"].to_numpy().astype(np.int64),
        "ask_sz": t["ask_sz_00"].to_numpy().astype(np.int64),
    })
    q["bid"] = q.bid.round(6)
    q["ask"] = q.ask.round(6)
    return q.sort_values(["ts", "instrument_id"], kind="stable").reset_index(drop=True)


# ---- external inputs (legacy bundle; the generic pieces live in optbt.data.sources) ------------------------------
class ExternalInputs:
    """Spot bars + T-bill ETF rate + ex-date dividend history, bundled. Thin wrapper over the generic sources."""

    def __init__(self, spot_src, rate_src, div_src, sources: dict):
        self.spot_src, self.rate_src, self.div_src, self.sources = spot_src, rate_src, div_src, sources

    @classmethod
    def from_files(cls, spot_csv: str, bil_csv: str, bil_div_json: str, div_json: str,
                   spot_max_age: str = "0min") -> "ExternalInputs":
        from optbt.data import sources as src
        sp = src.create("spot", {"source": "bars_file", "path": spot_csv, "ts_col": "datetime", "label": "start",
                                 "tag": SPOT_SOURCE, "max_age": spot_max_age})
        rt = src.create("rate", {"source": "tbill_etf", "prices": bil_csv, "dividends": bil_div_json,
                                 "window": RATE_WINDOW})
        dv = src.create("dividends", {"source": "exdate_history", "path": div_json})
        meta = {k: {"path": str(p), "sha256": file_sha256(str(p))}
                for k, p in dict(spot=spot_csv, bil=bil_csv, bil_divs=bil_div_json, divs=div_json).items()}
        return cls(sp, rt, dv, meta)

    def spot(self, ts: pd.Timestamp) -> float:
        """Close of the bar ending at ts. KeyError if that bar is missing."""
        v = self.spot_src.at(pd.DatetimeIndex([pd.Timestamp(ts)])).iloc[0]
        if pd.isna(v):
            raise KeyError(f"no bar ending at {ts}")
        return float(v)

    def spot_series(self, grid: pd.DatetimeIndex) -> pd.Series:
        return self.spot_src.at(grid)

    def rate(self, day) -> float:
        return self.rate_src.rate(day)

    def rate_asof(self, day) -> pd.Timestamp:
        return self.rate_src.asof(day)

    def div_forecast(self, asof, until) -> list[tuple[pd.Timestamp, float]]:
        return self.div_src.forecast(asof, until)


# ---- chain (delegates to the provider-agnostic pipeline) ---------------------------------------------------------
def build_chain(defs: pd.DataFrame, quotes: pd.DataFrame, ext: ExternalInputs,
                clock: Literal["1m", "all", "daily"] = "all", max_age_min: int = 390,
                block_min: int = 60) -> pd.DataFrame:
    """Canonical chain rows for one session from Databento frames and the legacy external bundle."""
    out = _pl.build_chain(defs, quotes, ext.spot_src, ext.rate_src, ext.div_src, clock=clock,
                          max_age_min=max_age_min, block_min=block_min)
    day = pd.Timestamp(out.ts.iloc[0]).normalize()
    out.attrs["div_forecast"] = [(str(e.date()), a) for e, a in
                                 ext.div_forecast(day, pd.to_datetime(defs.expiry).max() + pd.Timedelta("1D"))]
    return out


def ingest_day(definition_path: str, cbbo_path: str, ext: ExternalInputs, out_root: str, underlying: str = "SPY",
               clock: Literal["1m", "all", "daily"] = "all", source_meta: dict | None = None) -> dict:
    """One Databento day -> store (legacy entry point; same store as optbt.data.pipeline.ingest)."""
    defs = read_definitions(definition_path, underlying)
    quotes = read_cbbo(cbbo_path, defs.instrument_id.values)
    ch = build_chain(defs, quotes, ext, clock=clock)
    man = dict(**_pl.day_stats(ch, defs),
               source={"definition": definition_path, "cbbo": cbbo_path, **(source_meta or {})},
               source_sha256={"definition": file_sha256(definition_path), "cbbo": file_sha256(cbbo_path)},
               external=ext.sources, rate_source=RATE_SOURCE, div_forecast=ch.attrs["div_forecast"],
               spot_source=SPOT_SOURCE)
    return _pl.write_day(ch, out_root, underlying, clock, man, version=ADAPTER_VERSION)


# ---- raw DBN -> per-underlying Parquet subset (local derived cache; raw journals untouched) ----------------------
_UNDEF_PRICE = np.iinfo(np.int64).max
_UNDEF_TS = np.iinfo(np.uint64).max


def _px(a: np.ndarray):
    import pyarrow as pa
    return pa.array(a.astype(np.int64), mask=(a == _UNDEF_PRICE), type=pa.int64())


def _ts(a: np.ndarray):
    import pyarrow as pa
    return pa.array(a.astype(np.int64), mask=(a == _UNDEF_TS), type=pa.timestamp("ns", tz="UTC"))


def _str(a: np.ndarray):
    import pyarrow as pa
    return pa.array(np.char.decode(a, "ascii"), type=pa.string())


def extract_dbn(definition_dbn: str, cbbo_dbn: str, underlying: str, out_dir: str,
                chunk: int = 2_000_000) -> tuple[str, str]:
    """Decode one day's definition + cbbo-1m DBN, keep `underlying` only, and write two Parquet files with the column
    names, types and null convention of the Meridium Parquet (int64 fixed 1e-9 prices, null = undefined).
    The cbbo file is streamed in chunks and filtered by instrument_id before it is materialised."""
    import databento
    import pyarrow as pa

    meta = {b"databento:fixed_price_scale": str(PRICE_SCALE_INT).encode()}
    dstore = databento.DBNStore.from_file(definition_dbn)
    d = dstore.to_ndarray()
    d = d[np.char.decode(d["underlying"], "ascii") == underlying]
    dtab = pa.table({
        "ts_recv": _ts(d["ts_recv"]), "instrument_id": pa.array(d["instrument_id"], type=pa.uint32()),
        "raw_symbol": _str(d["raw_symbol"]), "instrument_class": _str(d["instrument_class"]),
        "expiration": _ts(d["expiration"]), "strike_price": _px(d["strike_price"]), "underlying": _str(d["underlying"]),
    })
    dtab = dtab.cast(dtab.schema.set(dtab.schema.get_field_index("strike_price"),
                                     pa.field("strike_price", pa.int64(), metadata=meta)))
    day = Path(definition_dbn).name.split(".")[0]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d_path, q_path = out / f"{day}.{underlying}.definition.parquet", out / f"{day}.{underlying}.cbbo-1m.parquet"
    pq.write_table(dtab, d_path)
    ids = np.unique(d["instrument_id"])
    writer = None
    qstore = databento.DBNStore.from_file(cbbo_dbn)
    schema = pa.schema([pa.field("ts_recv", pa.timestamp("ns", tz="UTC")), pa.field("instrument_id", pa.uint32()),
                        pa.field("bid_px_00", pa.int64(), metadata=meta), pa.field("ask_px_00", pa.int64(), metadata=meta),
                        pa.field("bid_sz_00", pa.uint32()), pa.field("ask_sz_00", pa.uint32())])
    try:
        for a in qstore.to_ndarray(count=chunk):
            a = a[np.isin(a["instrument_id"], ids)]
            if len(a) == 0:
                continue
            t = pa.table([_ts(a["ts_recv"]), pa.array(a["instrument_id"], type=pa.uint32()), _px(a["bid_px_00"]),
                          _px(a["ask_px_00"]), pa.array(a["bid_sz_00"], type=pa.uint32()),
                          pa.array(a["ask_sz_00"], type=pa.uint32())], schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(q_path, schema, compression="zstd")
            writer.write_table(t)
    finally:
        if writer is not None:
            writer.close()
    return str(d_path), str(q_path)
