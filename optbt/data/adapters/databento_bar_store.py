"""Mode A store: Databento OPRA daily trade bars -> a chain store the engine reads unchanged.

Row for session n (ts = n 16:00):
* price: the venue-median close of bar n (``optbt.engine.bars.consolidate``) with a modeled execution band
  bid/ask = ref -/+ max(half_frac * ref, min_half). This is NOT a quote: ``price_basis`` says so on every row and
  the manifest carries ``execution_mode = A_daily_trade_bar``.
* greeks (iv, delta, gamma, vega, theta): Black-Scholes from bar n-1's reference price, spot close n-1, the rate
  and dividend yield as of n-1, T from n-1 16:00 (``greeks_asof``). So an engine decision taken at n selects strikes
  with information complete at n-1's close and fills at the next available bar (n): no same-bar fill.
* spot: SPY close of session n (independent stock data, for marking, hedging and settlement).
A contract without a bar on n has no row (the store loads ask > 0 only): it cannot be traded that day and its mark
is carried, flagged stale by the engine. A contract with a bar on n but none on n-1 has no greeks: not pickable.
"""
from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.data.manifest import write_manifests
from optbt.engine.bars import EXECUTION_MODE, consolidate
from optbt.pricing.bs import bs_greeks, implied_vol

ADAPTER_VERSION = "databento-bars-2"  # 2: ITM prices synchronised with the close (optbt.data.sync)
PRICE_BASIS = "bar_venue_median_close_band"
YEAR_SEC = 365 * 86400.0


@dataclass(frozen=True)
class BandCosts:
    half_frac: float = 0.05   # half-width of the execution band as a fraction of the reference price
    min_half: float = 0.01    # $/share floor (one tick)


def _greeks(cb: pd.DataFrame, spot_close: pd.Series, rate, qyield) -> pd.DataFrame:
    g = cb.copy()
    S = spot_close.reindex(g["day"]).to_numpy(float)
    T = ((g["expiry"] + pd.Timedelta("16h") - (g["day"] + pd.Timedelta("16h"))).dt.total_seconds() / YEAR_SEC).to_numpy()
    days = g["day"].unique()
    rmap = {d: rate(d) for d in days}
    qmap = {d: qyield(d) for d in days}
    r = g["day"].map(rmap).to_numpy(float)
    q = g["day"].map(qmap).to_numpy(float)
    ok = np.isfinite(S) & (T > 0) & (g["ref"].to_numpy() > 0)
    g, S, T, r, q = g[ok], S[ok], T[ok], r[ok], q[ok]
    typ, K = g["type"].to_numpy(), g["strike"].to_numpy(float)
    iv = implied_vol(g["ref"].to_numpy(float), S, K, T, r, q, typ)
    gk = bs_greeks(S, K, T, np.where(np.isfinite(iv), iv, 0.2), r, q, typ)
    bad = ~np.isfinite(iv)
    out = g[["day", "expiry", "type", "strike"]].copy()
    out["iv"] = iv
    for k in ("delta", "gamma", "vega", "theta"):
        out[k] = np.where(bad, np.nan, gk[k])
    return out


def bar_chain(bars: pd.DataFrame, spot_close: pd.Series, rate, qyield, costs: BandCosts = BandCosts(),
              root: str = "SPY", oi: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mapped venue bars (ts_event, symbol, publisher_id, close, volume) -> canonical chain rows (see module doc)."""
    return consolidated_chain(consolidate(bars), spot_close, rate, qyield, costs, root, oi)


def consolidated_chain(cb: pd.DataFrame, spot_close: pd.Series, rate, qyield, costs: BandCosts = BandCosts(),
                       root: str = "SPY", oi: pd.DataFrame | None = None) -> pd.DataFrame:
    """Already-consolidated bars (day, root, expiry, type, strike, ref, lo, hi, volume, venues) -> chain rows."""
    cb = cb[cb["root"] == root]
    days = pd.DatetimeIndex(sorted(cb["day"].unique()))
    nxt = pd.Series(days[1:], index=days[:-1])
    g = _greeks(cb, spot_close, rate, qyield)
    g["greeks_asof"] = g["day"]
    g["day"] = g["day"].map(nxt)                       # bar n-1 greeks serve session n
    g = g[g["day"].notna()]
    p = cb[cb["day"].isin(days[1:])].copy()
    half = np.maximum(costs.half_frac * p["ref"].to_numpy(), costs.min_half)
    p["bid"] = np.maximum(p["ref"].to_numpy() - half, 0.0)
    p["ask"] = p["ref"].to_numpy() + half
    ch = p.merge(g, on=["day", "expiry", "type", "strike"], how="left", validate="one_to_one")
    S = spot_close.reindex(ch["day"]).to_numpy(float)
    if oi is not None:
        ch = ch.merge(oi, on=["day", "expiry", "type", "strike"], how="left", validate="one_to_one")
    else:
        ch["oi"] = pd.array([pd.NA] * len(ch), dtype="Int64")
    out = pd.DataFrame({
        "ts": ch["day"] + pd.Timedelta("16h"), "underlying": root, "expiry": ch["expiry"].dt.strftime("%Y-%m-%d"),
        "type": ch["type"], "strike": ch["strike"].astype(float), "root": root, "bid": ch["bid"], "ask": ch["ask"],
        "iv": ch["iv"], "delta": ch["delta"], "gamma": ch["gamma"], "vega": ch["vega"], "theta": ch["theta"],
        "oi": ch["oi"].astype("Int64"), "spot_bid": S, "spot_ask": S, "multiplier": 100.0,
        "iv_source": "computed_bsm_bar_prev_session", "price_basis": PRICE_BASIS, "execution_mode": EXECUTION_MODE,
        "ref": ch["ref"], "price_src": ch["price_src"] if "price_src" in ch else "trade", "venue_lo": ch["lo"], "venue_hi": ch["hi"], "volume": ch["volume"], "venues": ch["venues"],
        "greeks_asof": ch["greeks_asof"], "multiplier_source": "assumed_standard_root",
    })
    out = out[np.isfinite(out["spot_bid"])]
    return out.sort_values(["ts", "expiry", "type", "strike"], kind="stable").reset_index(drop=True)


def write_store(chain: pd.DataFrame, out_root: str, market_dir: str, costs: BandCosts, source: dict,
                underlying: str = "SPY") -> list[dict]:
    """Year partitions under out_root/underlying=U/clock=daily plus market/ copied from market_dir (read only)."""
    part_root = Path(out_root) / f"underlying={underlying}" / "clock=daily"
    mans = []
    for y, df in chain.groupby(chain["ts"].dt.year):
        d = part_root / f"year={y}"
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "part.parquet", index=False)
        mans.append(dict(year=int(y), rows=len(df), first_ts=str(df.ts.min()), last_ts=str(df.ts.max()),
                         adapter_version=ADAPTER_VERSION, execution_mode=EXECUTION_MODE, price_basis=PRICE_BASIS,
                         band=asdict(costs), source=source,
                         greeks_with_prev_session=float(df.delta.notna().mean()),
                         created_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    write_manifests(part_root, mans)
    mk = Path(out_root) / "market"
    mk.mkdir(parents=True, exist_ok=True)
    for f in ("irx.parquet", "spy_close.parquet", "spy_div.parquet"):
        shutil.copyfile(Path(market_dir) / f, mk / f)
    return mans
