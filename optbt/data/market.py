"""Market inputs: spot (from the chain, parity-filled and flagged where missing), T-bill rate, dividends."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from optbt.data.store import chain_files
from optbt.data.manifest import data_version, read_manifests

SPOT_SPREAD_FALLBACK = 0.01  # $ when the chain carries no usable underlying quote (missing or crossed)


def _con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("SET enable_progress_bar=false")
    return c


def gap_windows(cal: pd.DatetimeIndex, missing: np.ndarray, overlap_days: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous runs of missing spot and, for each, the positions of chain snapshots within overlap_days BEFORE the
    run's first snapshot (its bias window; empty when the gap opens the calendar). Never looks past the gap start."""
    idx = np.flatnonzero(missing)
    if not len(idx):
        return []
    ok = np.flatnonzero(~missing)
    win = np.timedelta64(overlap_days, "D")
    out = []
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        t0 = cal.values[g[0]]
        out.append((g, ok[(cal.values[ok] < t0) & (cal.values[ok] >= t0 - win)]))
    return out


class MarketData:
    """Per-snapshot spot and daily rates/dividends for one underlying and one clock.

    spot: median of (spot_bid+spot_ask)/2 over chain rows with spot_bid > 0 at ts (source "chain").
    Where the chain has no underlying quote: put-call parity forward from the 3 strikes with smallest |C-P| on the
    nearest expiry with >= parity_min_dte calendar days, F = K + (C-P)e^{rT}, spot = F e^{-rT} + PV(dividends with
    ex-date before expiry, from the dividend calendar), minus that gap's own bias: the mean parity-minus-chain difference
    on chain snapshots within overlap_days before it (0, counted as unestimated, when none exist; source "parity").
    spot_override: externally supplied spot per ts (source = override_source), wins over both.
    rate: 3M T-bill (irx/100, as of the day, continuous use). qyield: trailing 365-day dividends / close.
    """

    def __init__(self, root: str, clock: Literal["daily", "all"] = "daily", underlying: str = "SPY",
                 spot_override: pd.Series | None = None, override_source: str = "external",
                 parity_min_dte: int = 7, overlap_days: int = 21):
        self.root, self.clock, self.underlying = Path(root), clock, underlying
        self.part = self.root / f"underlying={underlying}" / f"clock={clock}"
        self.data_version = data_version(read_manifests(self.part))
        mk = self.root / "market"
        self._irx = pd.read_parquet(mk / "irx.parquet")["irx"].astype(float) / 100.0
        self._irx.index = pd.to_datetime(self._irx.index)
        self.dividends = pd.read_parquet(mk / "spy_div.parquet")["div"].astype(float).sort_index()
        self.dividends.index = pd.to_datetime(self.dividends.index)
        self._close = pd.read_parquet(mk / "spy_close.parquet")["close"].astype(float)
        self._close.index = pd.to_datetime(self._close.index)
        self.close_series = self._close          # daily close of the underlying (external stock bars)
        self.rate_series = self._irx             # 3M T-bill, decimal
        agg = self._chain_spot(mk)
        self._cal = pd.DatetimeIndex(agg.index, name="ts")
        spot, spread = agg["s"].copy(), agg["sp"].copy()
        crossed = spread.notna() & (spread <= 0)  # crossed/locked underlying quote: no usable spread
        spread[crossed] = np.nan
        source = pd.Series(np.where(spot.notna(), "chain", ""), index=self._cal, dtype=object)
        self.parity_bias, self.qa = 0.0, {"parity_spot_ts": 0, "parity_overlap_n": 0, "parity_overlap_mae": np.nan,
                                         "spot_spread_fallback_ts": int(spread.isna().sum()),
                                         "spot_spread_crossed_ts": int(crossed.sum())}
        miss = spot.isna()
        if miss.any():
            W = gap_windows(self._cal, miss.values, overlap_days)
            g_all = np.concatenate([g for g, _ in W])
            w_all = np.concatenate([w for _, w in W]) if any(len(w) for _, w in W) else np.array([], int)
            par = self._parity(self._cal[np.unique(np.r_[g_all, w_all]).astype(int)], parity_min_dte)
            resid, wsum, nsum, unest, last = [], 0.0, 0, 0, pd.NaT
            for g, w in W:
                d = (par.reindex(self._cal[w]) - spot.iloc[w].values).dropna() if len(w) else pd.Series(dtype=float)
                b = float(d.mean()) if len(d) else 0.0
                unest += int(len(d) == 0)
                fill = par.reindex(self._cal[g]) - b
                spot.iloc[g] = fill.values
                source.iloc[g] = np.where(fill.notna().values, "parity", "")
                resid.append(d - b)
                wsum, nsum = wsum + b * len(d), nsum + len(d)
                if len(d):
                    last = d.index.max() if pd.isna(last) else max(last, d.index.max())
            r = pd.concat(resid) if resid else pd.Series(dtype=float)
            self.parity_bias = wsum / nsum if nsum else 0.0
            self.qa.update(parity_overlap_n=int(nsum), parity_overlap_mae=float(r.abs().mean()) if len(r) else np.nan,
                           parity_overlap_side="before", parity_overlap_last_ts=last, parity_bias_unestimated=unest,
                           parity_spot_ts=int((source.iloc[g_all] == "parity").sum()), parity_gaps=len(W))
        if spot_override is not None:
            ov = spot_override.copy()
            ov.index = pd.to_datetime(ov.index)
            ov = ov[ov.index.isin(self._cal)]
            spot[ov.index] = ov.values
            source[ov.index] = override_source
            self.qa["override_spot_ts"] = int(len(ov))
        self.qa["spot_missing_ts"] = int(spot.isna().sum())
        self.spot_series = spot.astype(float)
        self.spot_source_series = source
        self.spot_spread_series = spread.fillna(SPOT_SPREAD_FALLBACK).astype(float)
        self.params = dict(parity_min_dte=parity_min_dte, overlap_days=overlap_days, override_source=override_source)

    @property
    def version(self) -> str:
        """Hash of every market input a run reads: chain data version, spot (incl. fills/overrides) and its sources,
        spot spreads, rates, dividends, closes and the fill parameters."""
        import hashlib
        key = (self.data_version, id(self.spot_series), id(self.spot_spread_series), id(self.dividends))
        cached = self.__dict__.get("_version_cache")
        if cached and cached[0] == key:
            return cached[1]
        h = hashlib.sha256(self.data_version.encode())
        for x in (self.spot_series, self.spot_spread_series, self._irx, self.dividends, self._close):
            h.update(pd.util.hash_pandas_object(x, index=True).values.tobytes())
        h.update(self.spot_source_series.astype(str).str.cat(sep="|").encode())
        h.update(repr(sorted(self.params.items())).encode())
        self._version_cache = (key, h.hexdigest()[:12])
        return self._version_cache[1]

    # ---- chain aggregates -------------------------------------------------------------------------------------
    def _chain_spot(self, mk: Path) -> pd.DataFrame:
        cache = mk / f"spot_{self.underlying}_{self.clock}_{self.data_version}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        df = _con().execute(f"""SELECT ts, median((spot_bid + spot_ask) / 2) FILTER (WHERE spot_bid > 0) AS s,
                median(spot_ask - spot_bid) FILTER (WHERE spot_bid > 0) AS sp
                FROM read_parquet({chain_files(self.part)}) GROUP BY ts ORDER BY ts""").df().set_index("ts")
        df.to_parquet(cache)
        return df

    def _parity(self, ts_list: pd.DatetimeIndex, min_dte: int) -> pd.Series:
        c = _con()
        c.register("want", pd.DataFrame({"ts": ts_list}))
        rows = c.execute(f"""SELECT r.ts, r.expiry, r.type, r.strike, (r.bid + r.ask) / 2 AS mid
                FROM read_parquet('{self.part}/*/part.parquet') r JOIN want w ON r.ts = w.ts
                WHERE r.bid > 0 AND r.ask > 0""").df()
        out = {}
        for ts, g in rows.groupby("ts"):
            day = ts.normalize()
            exps = sorted(e for e in g.expiry.unique() if (pd.Timestamp(e) - day).days >= min_dte)
            if not exps:
                continue
            e = exps[0]
            p = g[g.expiry == e].pivot_table(index="strike", columns="type", values="mid").dropna()
            if not {"C", "P"} <= set(p.columns) or p.empty:
                continue
            a = p.assign(d=(p.C - p.P).abs()).nsmallest(3, "d")
            T = (pd.Timestamp(e) + pd.Timedelta(16, "h") - ts).total_seconds() / (365 * 86400)
            r = self.rate(day)
            fwd = float(np.mean(a.index.values + (a.C - a.P).values * np.exp(r * T)))
            # spot = PV(forward) + PV(dividends going ex before expiry), from the dividend calendar
            dv = self.dividends[(self.dividends.index > day) & (self.dividends.index <= pd.Timestamp(e))]
            tau = (dv.index - day).days.values / 365.0
            out[ts] = fwd * np.exp(-r * T) + float(np.sum(dv.values * np.exp(-r * tau)))
        return pd.Series(out, dtype=float)

    # ---- accessors ----------------------------------------------------------------------------------------------
    def calendar(self, clock: str | None = None) -> pd.DatetimeIndex:
        if clock not in (None, self.clock):
            raise ValueError(f"MarketData built for clock={self.clock!r}, asked for {clock!r}")
        return self._cal

    def spot(self, ts) -> float:
        return float(self.spot_series.loc[pd.Timestamp(ts)])

    def spot_source(self, ts) -> str:
        return str(self.spot_source_series.loc[pd.Timestamp(ts)])

    def spot_spread(self, ts) -> float:
        return float(self.spot_spread_series.loc[pd.Timestamp(ts)])

    def rate(self, day) -> float:
        return float(self._irx.asof(pd.Timestamp(day).normalize()))

    def qyield(self, day) -> float:
        d = pd.Timestamp(day).normalize()
        dv = self.dividends[(self.dividends.index > d - pd.Timedelta(365, "D")) & (self.dividends.index <= d)].sum()
        return float(dv / self._close.asof(d))
