"""Databento OPRA ohlcv-1d / ohlcv-1h / statistics (long-history archive) -> one root's rows, mapped point-in-time.

Rules learned on the June 2013 SPY pilot (reports/databento/*-201306-v1.json):
* decode without SDK symbol mapping (100x faster) and map with the same-day definitions instead;
* instrument_id is reused across underlyings within a month, so the join key is (session day, instrument_id), never
  instrument_id alone (468 of 103,465 id-only matches were PSX/POT/HES/... rows);
* OPRA bars are per venue (publisher_id); consolidation is done in optbt.engine.bars, not here;
* 2013 definitions carry no contract multiplier (null sentinel), so only the standard OSI root is kept and the
  multiplier is flagged as assumed (`multiplier_source="assumed_standard_root"`).
"""
from __future__ import annotations

import glob
import time

import pandas as pd

NULL_I32 = 2**31 - 1


def _session_day_et(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def read_definitions(paths: list[str], root: str, chunk: int = 300_000) -> pd.DataFrame:
    import databento as db
    keep = ["ts_recv", "instrument_id", "raw_symbol", "security_update_action", "instrument_class", "expiration",
            "strike_price", "underlying", "contract_multiplier", "publisher_id"]
    pre, parts = f"{root:<6}", []
    for p in paths:
        for df in db.DBNStore.from_file(p).to_df(count=chunk, map_symbols=False):
            m = df["raw_symbol"].str.startswith(pre, na=False)
            if m.any():
                x = df.loc[m].reset_index()
                parts.append(x[[c for c in keep if c in x]])
    d = pd.concat(parts, ignore_index=True)
    d["day"] = _session_day_et(d["ts_recv"])
    d["multiplier_source"] = (d["contract_multiplier"] == NULL_I32).map(
        {True: "assumed_standard_root", False: "definition"})
    return d.drop_duplicates(["day", "instrument_id"], keep="last")


def map_rows(rows: pd.DataFrame, defs: pd.DataFrame, day_col: str = "day") -> tuple[pd.DataFrame, int]:
    """Inner join on (session day, instrument_id); returns (mapped rows with raw_symbol, n dropped as unmapped)."""
    m = rows.merge(defs[["day", "instrument_id", "raw_symbol", "multiplier_source"]],
                   left_on=[day_col, "instrument_id"], right_on=["day", "instrument_id"], how="left")
    bad = int(m["raw_symbol"].isna().sum())
    return m[m["raw_symbol"].notna()].rename(columns={"raw_symbol": "symbol"}), bad


def read_bars(paths: list[str], defs: pd.DataFrame, chunk: int = 500_000) -> tuple[pd.DataFrame, dict]:
    import databento as db
    t, n, parts = time.time(), 0, []
    ids = set(defs["instrument_id"])
    for p in paths:
        for df in db.DBNStore.from_file(p).to_df(count=chunk, map_symbols=False):
            n += len(df)
            x = df[df["instrument_id"].isin(ids)].reset_index()
            if len(x):
                parts.append(x)
    b = pd.concat(parts, ignore_index=True)
    b["day"] = b["ts_event"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()   # session stamp 00:00 UTC
    out, bad = map_rows(b, defs)
    return out, dict(decoded=n, id_candidates=len(b), mapped=len(out), dropped_unmapped=bad,
                     seconds=round(time.time() - t, 1))


def extract(raw_dir: str, period: str, root: str, out_dir: str) -> dict:
    """Bars + OI for one catalog period (e.g. '20130601-20130630') into out_dir/{ohlcv1d,stats}_<period>.parquet."""
    defs = read_definitions(sorted(glob.glob(f"{raw_dir}/opra-pillar-{period}.definition.*.dbn.zst")), root)
    bars, rep = read_bars(sorted(glob.glob(f"{raw_dir}/opra-pillar-{period}.ohlcv-1d.*.dbn.zst")), defs)
    bars.to_parquet(f"{out_dir}/ohlcv1d_{period}.{root}.parquet")
    return rep


def read_open_interest(paths: list[str], defs: pd.DataFrame, chunk: int = 500_000) -> pd.DataFrame:
    """stat_type 9 (open interest) mapped on (ET session day of ts_recv, instrument_id).

    One record per contract-day is expected; if several arrive the last by ts_recv wins (never summed)."""
    import databento as db
    parts = []
    ids = set(defs["instrument_id"])
    for p in paths:
        for df in db.DBNStore.from_file(p).to_df(count=chunk, map_symbols=False):
            x = df[(df["stat_type"] == 9) & df["instrument_id"].isin(ids)].reset_index()
            if len(x):
                parts.append(x[["ts_recv", "instrument_id", "quantity"]])
    s = pd.concat(parts, ignore_index=True)
    s["day"] = _session_day_et(s["ts_recv"])
    s, _ = map_rows(s, defs)
    s = s.sort_values("ts_recv").drop_duplicates(["day", "symbol"], keep="last")
    sym = s["symbol"].str
    return pd.DataFrame(dict(day=s["day"].values, expiry=pd.to_datetime("20" + sym[6:12], format="%Y%m%d").values,
                             type=sym[12].values, strike=(sym[13:].astype(int) / 1000.0).values,
                             oi=s["quantity"].astype("int64").values))
