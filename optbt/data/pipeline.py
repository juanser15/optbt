"""Provider-agnostic chain pipeline: normalised quotes + spot + rate + dividends -> canonical chain store.

Every quote source (optbt.data.sources) hands over the same two frames; everything after that -- snapshot grid,
as-of quotes, IV and greeks, parity QA, staging, compaction and manifest -- lives here once.

Conventions
- Snapshot t uses the last quote record at or before t in the same session (as-of); quote_age_min records its age.
- Clocks: 'daily' 15:30 (13:15 half day); 'all' hourly 10:30-15:30 like the CBOE store; '1m' every minute
  09:31-16:00, stored only as day files (never compacted into a year file).
- IV: Black-Scholes-Merton on the mid (European; early exercise ignored), NaN when bid = 0 or outside bounds.
  T = (expiry 16:00 ET - ts) / 365 days, as in the engine. oi is NA unless a source supplies it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from optbt.data.contract import validate_chain
from optbt.data.manifest import read_manifests, write_manifests
from optbt.pricing.bs import bs_greeks, implied_vol

PIPELINE_VERSION = "chain-pipeline-1"
DEF_COLUMNS = ("instrument_id", "root", "expiry", "type", "strike", "multiplier")
QUOTE_COLUMNS = ("ts", "instrument_id", "bid", "ask", "bid_sz", "ask_sz")
IV_SOURCE = "computed_bsm_mid"
ALL_TIMES = ("10:30", "11:30", "12:30", "13:30", "14:30", "15:30")  # CBOE 'all' clock
HALF_DAY_TIME = "13:15"
YEAR_SEC = 365 * 86400
IV_ITERS = 50  # bisection on [1e-4, 5]: bracket width 5 / 2**50 ~ 4e-15
CAT_COLUMNS = ("underlying", "type", "root", "iv_source", "spot_source")  # expiry stays str (date math downstream)
Clock = Literal["1m", "all", "daily"]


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
    return m.drop(columns="rec_ts").sort_values(["ts", "instrument_id"], kind="stable").reset_index(drop=True)


def snapshot_grid(day: pd.Timestamp, clock: Clock, last_quote: pd.Timestamp) -> pd.DatetimeIndex:
    day = pd.Timestamp(day).normalize()
    half = last_quote < day + pd.Timedelta("13h30min")
    if clock == "1m":
        end = HALF_DAY_TIME if half else "16:00"
        return pd.date_range(day + pd.Timedelta("9h31min"), day + pd.Timedelta(end + ":00"), freq="1min")
    if clock == "daily":
        return pd.DatetimeIndex([day + pd.Timedelta((HALF_DAY_TIME if half else "15:30") + ":00")])
    times = [t for t in ALL_TIMES if not half or t < HALF_DAY_TIME] + ([HALF_DAY_TIME] if half else [])
    return pd.DatetimeIndex(sorted(day + pd.Timedelta(t + ":00") for t in times))


def build_chain(defs: pd.DataFrame, quotes: pd.DataFrame, spot, rate, dividends, clock: Clock = "all",
                max_age_min: int = 390, block_min: int = 60) -> pd.DataFrame:
    """Canonical chain rows (CHAIN_COLUMNS first) plus provenance columns for one session.
    spot/rate/dividends are source objects (optbt.data.sources). The grid is processed in blocks of block_min
    snapshots to bound memory; the result does not depend on block_min."""
    days = quotes.ts.dt.normalize().unique()
    if len(days) != 1:
        raise ValueError(f"build_chain expects one session, got {len(days)} days")
    day = pd.Timestamp(days[0])
    rth = quotes[_minute_of_day(quotes.ts) >= 9 * 60 + 31]
    grid = snapshot_grid(day, clock, rth.ts.max())
    S = spot.at(grid)
    if S.isna().any():
        raise KeyError(f"spot missing for {list(S[S.isna()].index[:3])}")
    r = rate.rate(day)
    tag = spot.describe().get("tag", spot.describe().get("source"))
    parts, n_asof = [], 0
    for i in range(0, len(grid), block_min):
        blk, n = _build_block(defs, quotes, grid[i:i + block_min], S, r, dividends, tag, max_age_min)
        parts.append(blk)
        n_asof += n
    out = pd.concat(parts, ignore_index=True)  # blocks are ordered by ts and sorted inside
    for c in CAT_COLUMNS:
        out[c] = out[c].astype("category")
    out.attrs.update(n_asof=n_asof, rate=r, rate_asof=str(pd.Timestamp(rate.asof(day)).date()))
    validate_chain(out)
    return out


def _build_block(defs, quotes, grid, spot, r, dividends, spot_tag, max_age_min):
    g = asof_grid(quotes, grid, max_age_min=max_age_min)
    n_asof = len(g)
    g = g.merge(defs, on="instrument_id", how="inner", validate="many_to_one")
    g = g[g.ask.notna() & (g.ask > 0)].copy()  # no offer: no quote
    g["bid"] = g.bid.fillna(0.0)
    g["bid_sz"] = np.where(g.bid > 0, g.bid_sz, 0)
    g = g[g.bid <= g.ask]
    S = spot.reindex(g.ts).values
    T = ((pd.to_datetime(g.expiry) + pd.Timedelta("16h") - g.ts).dt.total_seconds() / YEAR_SEC).values
    g, S, T = g[T > 0], S[T > 0], T[T > 0]
    q = np.asarray(dividends.q(g.ts, g.expiry.values, S, T, r), dtype="float64")
    mid = (g.bid.values + g.ask.values) / 2.0
    typ = g.type.values
    iv = implied_vol(mid, S, g.strike.values, T, r, q, typ, iters=IV_ITERS)
    iv[g.bid.values <= 0] = np.nan
    gk = bs_greeks(S, g.strike.values, T, np.where(np.isfinite(iv), iv, 0.2), r, q, typ)
    nanv = ~np.isfinite(iv)
    oi = (g.oi.astype("Int64").array if "oi" in g else pd.array([pd.NA] * len(g), dtype="Int64"))
    out = pd.DataFrame({
        "ts": g.ts.values, "underlying": g.root.values, "expiry": g.expiry.values, "type": typ,
        "strike": g.strike.values, "root": g.root.values, "bid": g.bid.values, "ask": g.ask.values, "iv": iv,
        **{k: np.where(nanv, np.nan, gk[k]) for k in ("delta", "gamma", "vega", "theta")},
        "oi": oi, "spot_bid": S, "spot_ask": S, "multiplier": g.multiplier.values, "iv_source": IV_SOURCE,
        "spot_source": spot_tag, "rate": r, "q": q, "quote_age_min": g.quote_age_min.values,
        "bid_sz": g.bid_sz.values, "ask_sz": g.ask_sz.values, "instrument_id": g.instrument_id.values,
    })
    out = out.sort_values(["ts", "expiry", "type", "strike"], kind="stable").reset_index(drop=True)
    return out, n_asof


def parity_qa(chain: pd.DataFrame, band: float = 0.02) -> pd.DataFrame:
    """Auxiliary check only. Per (ts, expiry): median over near-the-money strikes of the put-call-parity forward
    K + (C - P) e^{rT} vs the model forward S e^{(r-q)T}, in bps."""
    c = chain[(chain.bid > 0) & ((chain.strike / chain.spot_bid - 1).abs() < band)]
    c = c.assign(mid=(c.bid + c.ask) / 2, type=c.type.astype(str))
    w = c.pivot_table(index=["ts", "expiry", "strike"], columns="type", values="mid").dropna()
    if w.empty or not {"C", "P"} <= set(w.columns):
        return pd.DataFrame(columns=["ts", "expiry", "resid_bps", "abs_resid_bps", "n"])
    k = c.drop_duplicates(["ts", "expiry", "strike"]).set_index(["ts", "expiry", "strike"]).loc[w.index]
    T = ((pd.to_datetime(k.index.get_level_values("expiry")) + pd.Timedelta("16h")
          - k.index.get_level_values("ts")).total_seconds() / YEAR_SEC).values
    f_par = k.index.get_level_values("strike").values + (w.C.values - w.P.values) * np.exp(k.rate.values * T)
    f_mod = k.spot_bid.values * np.exp((k.rate.values - k.q.values) * T)
    res = pd.DataFrame({"ts": k.index.get_level_values("ts"), "expiry": k.index.get_level_values("expiry"),
                        "resid_bps": (f_par / f_mod - 1) * 1e4})
    out = res.groupby(["ts", "expiry"]).resid_bps.agg(["median", "size"]).reset_index()
    out.columns = ["ts", "expiry", "resid_bps", "n"]
    out["abs_resid_bps"] = out.resid_bps.abs()
    return out


def implied_rate(chain: pd.DataFrame, min_days: int = 14, max_days: int = 100, band: float = 0.02) -> float | None:
    """QA only: median rate solving C - P = S e^{-qT} - K e^{-rT} on near-the-money pairs (given the q used)."""
    c = chain[(chain.bid > 0) & ((chain.strike / chain.spot_bid - 1).abs() < band)]
    c = c.assign(mid=(c.bid + c.ask) / 2, type=c.type.astype(str))
    w = c.pivot_table(index=["ts", "expiry", "strike"], columns="type", values="mid").dropna()
    if w.empty or not {"C", "P"} <= set(w.columns):
        return None
    k = c.drop_duplicates(["ts", "expiry", "strike"]).set_index(["ts", "expiry", "strike"]).loc[w.index]
    T = ((pd.to_datetime(k.index.get_level_values("expiry")) + pd.Timedelta("16h")
          - k.index.get_level_values("ts")).total_seconds() / YEAR_SEC).values
    ok = (T > min_days / 365) & (T < max_days / 365)
    if not ok.any():
        return None
    K = k.index.get_level_values("strike").values
    disc = (k.spot_bid.values * np.exp(-k.q.values * T) - (w.C.values - w.P.values)) / K
    with np.errstate(invalid="ignore", divide="ignore"):
        r = -np.log(disc[ok]) / T[ok]
    r = r[np.isfinite(r)]
    return float(np.median(r)) if len(r) else None


# ---- store -----------------------------------------------------------------------------------------------------
def day_stats(ch: pd.DataFrame, defs: pd.DataFrame) -> dict:
    qa = parity_qa(ch)
    return dict(rows=int(len(ch)), instruments=int(ch.instrument_id.nunique()), expiries=int(ch.expiry.nunique()),
                first_ts=str(ch.ts.min()), last_ts=str(ch.ts.max()),
                snapshot_times=sorted(ch.ts.dt.strftime("%H:%M").unique().tolist()),
                dropped_root=int(defs.attrs.get("dropped_root", 0)), dropped_no_ask=int(ch.attrs["n_asof"] - len(ch)),
                iv_coverage=float(ch.iv.notna().mean()), rate=ch.attrs["rate"], rate_asof=ch.attrs["rate_asof"],
                iv_source=IV_SOURCE, parity_median_abs_bps=float(qa.abs_resid_bps.median()) if len(qa) else None,
                quote_age_p95_min=float(np.percentile(ch.quote_age_min, 95)), implied_rate_2w_3m=implied_rate(ch))


def write_day(ch: pd.DataFrame, out_root: str, underlying: str, clock: Clock, day_manifest: dict,
              version: str = PIPELINE_VERSION) -> dict:
    """Stage the session under clock=C/_days/, recompact year=YYYY/part.parquet from staged days (not for '1m'),
    and merge the year manifest. Re-writing a day replaces it (idempotent)."""
    day = pd.Timestamp(ch.ts.iloc[0]).normalize()
    part = Path(out_root) / f"underlying={underlying}" / f"clock={clock}"
    stage = part / "_days"
    stage.mkdir(parents=True, exist_ok=True)
    ch.to_parquet(stage / f"date={day.date()}.parquet", index=False)
    dm = dict(date=str(day.date()), **day_manifest)
    y = day.year
    prev = {m["year"]: m for m in read_manifests(part)}.get(y, {})
    days = {d["date"]: d for d in prev.get("days", [])}
    days[dm["date"]] = dm
    days_sorted = [days[k] for k in sorted(days)]
    sha = hashlib.sha256(json.dumps([{k: v for k, v in d.items() if k in ("date", "sources", "source_sha256")}
                                     for d in days_sorted], sort_keys=True, default=str).encode()).hexdigest()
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
                                days=days_sorted, adapter_version=version,
                                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))])
    return dm


def ingest(chain, spot, rate, dividends, out_root: str, clocks=("all", "daily"), days=None,
           underlying: str | None = None) -> list[dict]:
    """Run sources -> store for each day (quotes loaded once per day) and each clock. Returns one record per
    (day, clock). A priced chain source (vendor greeks) is delegated to its own ingest."""
    if getattr(chain, "priced", False):
        return [dict(clock=c, partitions=chain.ingest(out_root, c)) for c in clocks]
    underlying = underlying or chain.underlying
    days = [pd.Timestamp(d) for d in (days if days is not None else chain.days())]
    out = []
    for d in days:
        defs, quotes = chain.load(d)
        sources = dict(chain=chain.describe(d), spot=spot.describe(), rate=rate.describe(),
                       dividends=dividends.describe(d))
        for c in clocks:
            ch = build_chain(defs, quotes, spot, rate, dividends, clock=c)
            dm = write_day(ch, out_root, underlying, c, dict(**day_stats(ch, defs), sources=sources))
            out.append(dict(clock=c, **dm))
    return out


def ingest_config(path: str) -> list[dict]:
    """YAML: underlying, out, clocks, days (optional), chain/spot/rate/dividends: {source: name, **params}.
    Paths in chain specs may be templates with {date:%Y%m%d}."""
    import yaml

    from optbt.data import sources as src
    cfg = yaml.safe_load(Path(path).read_text())
    und = cfg["underlying"]
    chain_spec = dict(cfg["chain"])
    chain_spec.setdefault("underlying", und)
    chain = src.create("chain", chain_spec)
    clocks = cfg.get("clocks", ["all", "daily"])
    if getattr(chain, "priced", False):
        return ingest(chain, None, None, None, cfg["out"], clocks)
    spot = src.create("spot", cfg["spot"])
    rate = src.create("rate", cfg["rate"])
    divs = src.create("dividends", cfg.get("dividends", {"source": "none"}))
    days = cfg.get("days")
    if isinstance(days, dict):  # {start, end}: days the chain source has inside the range
        lo, hi = pd.Timestamp(days["start"]), pd.Timestamp(days["end"])
        days = [d for d in chain.days() if lo <= d <= hi]
    return ingest(chain, spot, rate, divs, cfg["out"], clocks, days, und)
