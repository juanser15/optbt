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
from optbt.pricing.bs import bs_greeks, implied_vol

ADAPTER_VERSION = "databento-1"
PRICE_SCALE = 1e-9
PRICE_SCALE_INT = 1_000_000_000
TZ = "America/New_York"
IV_SOURCE = "computed_bsm_mid"
SPOT_SOURCE = "ext_1m_bar_close"
RATE_SOURCE = "bil_tr21_cc"
RATE_WINDOW = 21  # trading days
ALL_TIMES = ("10:30", "11:30", "12:30", "13:30", "14:30", "15:30")  # CBOE 'all' clock
HALF_DAY_TIME = "13:15"
IV_ITERS = 50  # bisection on [1e-4, 5]: bracket width 5 / 2**50 ~ 4e-15
CAT_COLUMNS = ("underlying", "type", "root", "iv_source", "spot_source")  # expiry stays str (date math downstream)
YEAR_SEC = 365 * 86400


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


def _minute_of_day(ts: pd.Series) -> np.ndarray:
    """minutes since midnight, integer arithmetic on datetime64[ns] (strftime on millions of rows is ~13 s)"""
    ns = ts.values.astype("datetime64[ns]").astype(np.int64)
    return (ns % (86_400 * 10**9)) // (60 * 10**9)


def asof_grid(quotes: pd.DataFrame, grid: pd.DatetimeIndex, max_age_min: int = 390,
              session_open: str = "09:31") -> pd.DataFrame:
    """Last record at or before each grid time per instrument, from the same session, no older than max_age_min."""
    hh, mm = (int(x) for x in session_open.split(":"))
    q = quotes[_minute_of_day(quotes.ts) >= hh * 60 + mm]
    if q.empty or len(grid) == 0:
        return q.iloc[:0].assign(quote_age_min=pd.Series(dtype="int64"))
    ids = np.unique(q.instrument_id.values)
    g = pd.DataFrame({"ts": np.repeat(grid.values, len(ids)), "instrument_id": np.tile(ids, len(grid))})
    g = g.sort_values("ts", kind="stable")
    r = q.rename(columns={"ts": "rec_ts"}).sort_values("rec_ts", kind="stable")
    m = pd.merge_asof(g, r, left_on="ts", right_on="rec_ts", by="instrument_id", direction="backward")
    m = m.dropna(subset=["rec_ts"])
    m = m[m.rec_ts.dt.normalize() == m.ts.dt.normalize()]
    m["quote_age_min"] = ((m.ts - m.rec_ts).dt.total_seconds() // 60).astype("int64")
    m = m[m.quote_age_min <= max_age_min]
    return (m.drop(columns="rec_ts").sort_values(["ts", "instrument_id"], kind="stable").reset_index(drop=True))


# ---- external inputs -------------------------------------------------------------------------------------------
def _third_friday(y: int, m: int) -> pd.Timestamp:
    d = pd.Timestamp(y, m, 1)
    return d + pd.Timedelta(days=(4 - d.weekday()) % 7 + 14)


@dataclass
class ExternalInputs:
    """Independent spot, rate and dividend inputs. Every accessor uses only information available at its as-of time."""
    bars: pd.DataFrame  # index: minute-start naive ET; column close
    bil: pd.DataFrame  # index: date; column close
    bil_divs: pd.Series  # ex_date -> amount
    divs: pd.Series  # ex_date -> amount
    sources: dict = field(default_factory=dict)

    @classmethod
    def from_files(cls, spot_csv: str, bil_csv: str, bil_div_json: str, div_json: str) -> "ExternalInputs":
        bars = pd.read_csv(spot_csv, parse_dates=["datetime"]).set_index("datetime").sort_index()
        if not bars.index.is_unique:
            raise ValueError(f"duplicate bar timestamps in {spot_csv}")
        bil = pd.read_csv(bil_csv, parse_dates=["datetime"]).set_index("datetime").sort_index()

        def _divs(p):
            j = json.loads(Path(p).read_text())
            s = pd.Series({pd.Timestamp(d["ex_date"]): float(d["amount"]) for d in j["dividends"]}).sort_index()
            return s
        src = {k: {"path": str(p), "sha256": file_sha256(str(p))}
               for k, p in dict(spot=spot_csv, bil=bil_csv, bil_divs=bil_div_json, divs=div_json).items()}
        return cls(bars[["close"]], bil[["close"]], _divs(bil_div_json), _divs(div_json), src)

    def spot(self, ts: pd.Timestamp) -> float:
        """Close of the bar ending at ts (labelled ts - 1 minute). KeyError if that bar is missing."""
        return float(self.bars.close.loc[pd.Timestamp(ts) - pd.Timedelta(minutes=1)])

    def spot_series(self, grid: pd.DatetimeIndex) -> pd.Series:
        lab = grid - pd.Timedelta(minutes=1)
        s = self.bars.close.reindex(lab)
        s.index = grid
        return s

    def _bil_window(self, day: pd.Timestamp) -> pd.DataFrame:
        b = self.bil[self.bil.index < pd.Timestamp(day).normalize()]
        if len(b) < RATE_WINDOW + 1:
            raise ValueError(f"need {RATE_WINDOW + 1} T-bill ETF closes before {day.date()}, have {len(b)}")
        return b.iloc[-(RATE_WINDOW + 1):]

    def rate_asof(self, day: pd.Timestamp) -> pd.Timestamp:
        return self._bil_window(day).index[-1]

    def rate(self, day: pd.Timestamp) -> float:
        b = self._bil_window(day)
        px = b.close.values
        dv = self.bil_divs.reindex(b.index).fillna(0.0).values  # ex-date cash added back on its ex-date
        tr = np.cumprod(np.r_[1.0, (px[1:] + dv[1:]) / px[:-1]])
        yrs = (b.index[-1] - b.index[0]).days / 365.0
        return float(np.log(tr[-1]) / yrs)

    def div_forecast(self, asof: pd.Timestamp, until: pd.Timestamp) -> list[tuple[pd.Timestamp, float]]:
        """Quarterly dividends with ex-date in [asof+1d, until), from data known before asof."""
        asof = pd.Timestamp(asof).normalize()
        known = self.divs[self.divs.index < asof]
        if known.empty:
            raise ValueError(f"no dividend history before {asof.date()}")
        out = []
        y, m = asof.year, ((asof.month - 1) // 3 + 1) * 3
        while True:
            ex = _third_friday(y, m)
            if ex >= pd.Timestamp(until):
                break
            if ex > asof:
                prior = known[(known.index.year == y - 1) & (known.index.month == m)]
                out.append((ex, float(prior.iloc[-1] if len(prior) else known.iloc[-1])))
            m += 3
            if m > 12:
                y, m = y + 1, m - 12
        return out


# ---- chain -----------------------------------------------------------------------------------------------------
def snapshot_grid(day: pd.Timestamp, clock: Literal["1m", "all", "daily"], last_quote: pd.Timestamp) -> pd.DatetimeIndex:
    day = pd.Timestamp(day).normalize()
    half = last_quote < day + pd.Timedelta(hours=13, minutes=30)
    if clock == "1m":
        end = HALF_DAY_TIME if half else "16:00"
        return pd.date_range(day + pd.Timedelta("9h31min"), day + pd.Timedelta(end + ":00"), freq="1min")
    if clock == "daily":
        return pd.DatetimeIndex([day + pd.Timedelta((HALF_DAY_TIME if half else "15:30") + ":00")])
    times = [t for t in ALL_TIMES if not half or t < HALF_DAY_TIME] + ([HALF_DAY_TIME] if half else [])
    return pd.DatetimeIndex(sorted(day + pd.Timedelta(t + ":00") for t in times))


def build_chain(defs: pd.DataFrame, quotes: pd.DataFrame, ext: ExternalInputs,
                clock: Literal["1m", "all", "daily"] = "all", max_age_min: int = 390,
                block_min: int = 60) -> pd.DataFrame:
    """Canonical chain rows (CHAIN_COLUMNS first) plus provenance columns. One session (day) of quotes.
    The grid is processed in blocks of block_min snapshots to bound memory; the result does not depend on it."""
    days = quotes.ts.dt.normalize().unique()
    if len(days) != 1:
        raise ValueError(f"build_chain expects one session, got {len(days)} days")
    day = pd.Timestamp(days[0])
    rth = quotes[_minute_of_day(quotes.ts) >= 9 * 60 + 31]
    grid = snapshot_grid(day, clock, rth.ts.max())
    spot = ext.spot_series(grid)
    if spot.isna().any():
        raise KeyError(f"external spot missing for {list(spot[spot.isna()].index[:3])}")
    r = ext.rate(day)
    fc = ext.div_forecast(day, pd.to_datetime(defs.expiry).max() + pd.Timedelta("1D"))
    parts, n_asof = [], 0
    for i in range(0, len(grid), block_min):
        blk, n = _build_block(defs, quotes, grid[i:i + block_min], spot, r, fc, max_age_min)
        parts.append(blk)
        n_asof += n
    out = pd.concat(parts, ignore_index=True)  # blocks are ordered by ts and sorted inside
    for c in CAT_COLUMNS:
        out[c] = out[c].astype("category")
    out.attrs.update(n_asof=n_asof, rate=r, rate_asof=str(ext.rate_asof(day).date()),
                     div_forecast=[(str(e.date()), a) for e, a in fc])
    validate_chain(out)
    return out


def _build_block(defs, quotes, grid, spot, r, fc, max_age_min):
    g = asof_grid(quotes, grid, max_age_min=max_age_min)
    n_asof = len(g)
    g = g.merge(defs, on="instrument_id", how="inner", validate="many_to_one")
    g = g[g.ask.notna() & (g.ask > 0)].copy()  # no offer: no quote
    g["bid"] = g.bid.fillna(0.0)
    g["bid_sz"] = np.where(g.bid > 0, g.bid_sz, 0)
    g = g[g.bid <= g.ask]
    S = spot.reindex(g.ts).values
    exp_dt = pd.to_datetime(g.expiry) + pd.Timedelta(hours=16)
    T = ((exp_dt - g.ts).dt.total_seconds() / YEAR_SEC).values
    g = g[T > 0]
    S, T = S[T > 0], T[T > 0]
    # dividend PV per (ts, expiry) -> continuous yield
    pv = np.zeros(len(g))
    for ex, amt in fc:
        t_ex = (ex - g.ts).dt.total_seconds().values / YEAR_SEC
        pv += np.where(ex <= pd.to_datetime(g.expiry).values, amt * np.exp(-r * np.maximum(t_ex, 0.0)), 0.0)
    q = -np.log1p(-pv / S) / T
    mid = (g.bid.values + g.ask.values) / 2.0
    typ = g.type.values
    iv = implied_vol(mid, S, g.strike.values, T, r, q, typ, iters=IV_ITERS)
    iv[g.bid.values <= 0] = np.nan
    gk = bs_greeks(S, g.strike.values, T, np.where(np.isfinite(iv), iv, 0.2), r, q, typ)
    nanv = ~np.isfinite(iv)
    out = pd.DataFrame({
        "ts": g.ts.values, "underlying": g.root.values, "expiry": g.expiry.values, "type": typ,
        "strike": g.strike.values, "root": g.root.values, "bid": g.bid.values, "ask": g.ask.values, "iv": iv,
        **{k: np.where(nanv, np.nan, gk[k]) for k in ("delta", "gamma", "vega", "theta")},
        "oi": pd.array([pd.NA] * len(g), dtype="Int64"),
        "spot_bid": S, "spot_ask": S, "multiplier": g.multiplier.values, "iv_source": IV_SOURCE,
        "spot_source": SPOT_SOURCE, "rate": r, "q": q, "quote_age_min": g.quote_age_min.values,
        "bid_sz": g.bid_sz.values, "ask_sz": g.ask_sz.values, "instrument_id": g.instrument_id.values,
    })
    out = out.sort_values(["ts", "expiry", "type", "strike"], kind="stable").reset_index(drop=True)
    return out, n_asof


def parity_qa(chain: pd.DataFrame, band: float = 0.02) -> pd.DataFrame:
    """Auxiliary check only. Per (ts, expiry): median over near-the-money strikes of the put-call-parity forward
    K + (C - P) e^{rT} vs the model forward S e^{(r-q)T}, in bps."""
    c = chain[(chain.bid > 0) & ((chain.strike / chain.spot_bid - 1).abs() < band)]
    c = c.assign(mid=(c.bid + c.ask) / 2)
    w = c.pivot_table(index=["ts", "expiry", "strike"], columns="type", values="mid").dropna()
    if w.empty:
        return pd.DataFrame(columns=["ts", "expiry", "resid_bps", "abs_resid_bps", "n"])
    k = c.drop_duplicates(["ts", "expiry", "strike"]).set_index(["ts", "expiry", "strike"]).loc[w.index]
    T = ((pd.to_datetime(k.index.get_level_values("expiry")) + pd.Timedelta(hours=16)
          - k.index.get_level_values("ts")).total_seconds() / YEAR_SEC).values
    f_par = k.index.get_level_values("strike").values + (w.C.values - w.P.values) * np.exp(k.rate.values * T)
    f_mod = k.spot_bid.values * np.exp((k.rate.values - k.q.values) * T)
    res = pd.DataFrame({"ts": k.index.get_level_values("ts"), "expiry": k.index.get_level_values("expiry"),
                        "resid_bps": (f_par / f_mod - 1) * 1e4})
    out = res.groupby(["ts", "expiry"]).resid_bps.agg(["median", "size"]).reset_index()
    out.columns = ["ts", "expiry", "resid_bps", "n"]
    out["abs_resid_bps"] = out.resid_bps.abs()
    return out


# ---- store -----------------------------------------------------------------------------------------------------
def ingest_day(definition_path: str, cbbo_path: str, ext: ExternalInputs, out_root: str, underlying: str = "SPY",
               clock: Literal["1m", "all", "daily"] = "all", source_meta: dict | None = None) -> dict:
    """Build one session, stage it under clock=C/_days/, recompact year=YYYY/part.parquet from staged days, and merge
    the year manifest. Re-ingesting a day replaces it (idempotent). Source files are only read."""
    defs = read_definitions(definition_path, underlying)
    quotes = read_cbbo(cbbo_path, defs.instrument_id.values)
    ch = build_chain(defs, quotes, ext, clock=clock)
    day = pd.Timestamp(ch.ts.iloc[0]).normalize()
    part = Path(out_root) / f"underlying={underlying}" / f"clock={clock}"
    stage = part / "_days"
    stage.mkdir(parents=True, exist_ok=True)
    day_file = stage / f"date={day.date()}.parquet"
    ch.to_parquet(day_file, index=False)
    qa = parity_qa(ch)
    dm = dict(date=str(day.date()), rows=int(len(ch)), instruments=int(ch.instrument_id.nunique()),
              expiries=int(ch.expiry.nunique()), first_ts=str(ch.ts.min()), last_ts=str(ch.ts.max()),
              snapshot_times=sorted(ch.ts.dt.strftime("%H:%M").unique().tolist()),
              source={"definition": definition_path, "cbbo": cbbo_path, **(source_meta or {})},
              source_sha256={"definition": file_sha256(definition_path), "cbbo": file_sha256(cbbo_path)},
              external=ext.sources, dropped_root=int(defs.attrs.get("dropped_root", 0)),
              dropped_no_ask=int(ch.attrs["n_asof"] - len(ch)), iv_coverage=float(ch.iv.notna().mean()),
              rate=ch.attrs["rate"], rate_source=RATE_SOURCE, rate_asof=ch.attrs["rate_asof"],
              div_forecast=ch.attrs["div_forecast"], spot_source=SPOT_SOURCE, iv_source=IV_SOURCE,
              parity_median_abs_bps=float(qa.abs_resid_bps.median()) if len(qa) else None,
              quote_age_p95_min=float(np.percentile(ch.quote_age_min, 95)))
    y = day.year
    prev = {m["year"]: m for m in read_manifests(part)}.get(y, {})
    days = {d["date"]: d for d in prev.get("days", [])}
    days[dm["date"]] = dm
    days_sorted = [days[k] for k in sorted(days)]
    sha = hashlib.sha256("".join(d["source_sha256"]["cbbo"] + d["source_sha256"]["definition"]
                                 for d in days_sorted).encode()).hexdigest()
    if clock == "1m":  # read per day; a year of minute snapshots (~1e9 rows) is never compacted
        rows, t0, t1 = sum(d["rows"] for d in days_sorted), days_sorted[0]["first_ts"], days_sorted[-1]["last_ts"]
        times = ["minute"]
    else:
        files = sorted(stage.glob(f"date={y}-*.parquet"))
        yd = part / f"year={y}"
        yd.mkdir(exist_ok=True)
        full = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        full = full.sort_values(["ts", "expiry", "type", "strike"], kind="stable").reset_index(drop=True)
        validate_chain(full)
        full.to_parquet(yd / "part.parquet", index=False)
        rows, t0, t1 = int(len(full)), str(full.ts.min()), str(full.ts.max())
        times = sorted(full.ts.dt.strftime("%H:%M").unique().tolist())
    write_manifests(part, [dict(year=y, rows=rows, first_ts=t0, last_ts=t1, snapshot_times=times, sha256=sha,
                                days=days_sorted, adapter_version=ADAPTER_VERSION,
                                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))])
    return dm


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
