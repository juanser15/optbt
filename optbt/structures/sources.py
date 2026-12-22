"""Price sources for the structure engine.

MinuteSource   consolidated 1-minute bid/ask (MinuteStore). Mid = (bid + ask) / 2, half-spread = (ask - bid) / 2, quotes at most 5 min old.
HourSource     hourly TRADE bars: there is no bid/ask before December 2025. For every expiry and hour a forward and a smooth smile are fitted
               to the hour's trades (tools/build_hour_smiles.py); prices come from that fit, half-spreads from the table measured on the
               2026 quotes. Grid points are the hour ends 10:00 .. 16:00."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore, build_session, close_minute
from optbt.intraday.engine import YEAR_MIN
from optbt.pricing.bs import bs_greeks, bs_price, implied_vol

MAX_AGE = 5


def years_left(day, end, m, expiry):
    d = int(np.busday_count(pd.Timestamp(day).date(), pd.Timestamp(expiry).date())) if expiry > day else 0
    return np.maximum(end - np.asarray(m, float), 0) / YEAR_MIN + d / 252.0


class MinuteView:
    entry_lag = 1

    def __init__(self, s, day):
        self.day, self.s, self.settle, self.m = day, s, s.settle, np.arange(s.end + 1)
        c = s.contracts
        self.ix = {(e, t, float(k)): i for i, (e, t, k) in enumerate(zip(c.expiry, c["type"], c.strike))}
        self.dte = {e: int(d) for e, d in zip(c.expiry, c.dte)}

    def forward(self, e):
        d = self.dte.get(e)
        f = self.s.F.get(d) if d is not None else None
        return np.full(len(self.m), np.nan) if f is None else np.where(self.s.F_age[d] <= MAX_AGE, f, np.nan)

    def chain(self, e, j):
        s, c = self.s, self.s.contracts
        ix = c.index[c.expiry == e].to_numpy()
        b, a, ok = s.bid[ix, j], s.ask[ix, j], s.age[ix, j] <= MAX_AGE
        ok &= (b > 0) & (a >= b)
        ix, mid = ix[ok], ((a + b) / 2)[ok]
        F, T = self.forward(e)[j], float(years_left(self.day, s.end, j, e))
        if len(ix) == 0 or not np.isfinite(F) or T <= 0:
            return None
        k, ty = c.strike.to_numpy(float)[ix], c["type"].to_numpy()[ix]
        iv = implied_vol(mid, F, k, T, 0.0, 0.0, ty)
        dl = bs_greeks(F, k, T, np.where(np.isfinite(iv), iv, 0.2), 0.0, 0.0, ty)["delta"]
        return pd.DataFrame(dict(type=ty, strike=k, mid=mid, iv=iv, delta=np.where(np.isfinite(iv), dl, np.nan)))

    def path(self, legs):
        n = len(self.m)
        mid, hs = np.full((len(legs), n), np.nan), np.full((len(legs), n), np.nan)
        for i, (e, t, k) in enumerate(legs):
            x = self.ix.get((e, t, float(k)))
            if x is not None:
                b, a = self.s.bid[x], self.s.ask[x]
                ok = (a > 0) & (a >= b) & (self.s.age[x] <= MAX_AGE)      # no bid is a real quote: 0 x 0.05
                mid[i], hs[i] = np.where(ok, (a + b) / 2, np.nan), np.where(ok, (a - b) / 2, np.nan)
        return mid, hs


class MinuteSource:
    kind = "minute"
    label = "1-minute bid/ask"

    def __init__(self, store: MinuteStore, root: str):
        self.store, self.root, self._c = store, root, OrderedDict()

    def days(self):
        return self.store.days(self.root)

    def _contracts(self, day):
        if day not in self._c:
            self._c[day] = pd.read_parquet(self.store.base / self.root / f"c_{day:%Y%m%d}.parquet")
            self._c[day]["expiry"] = pd.to_datetime(self._c[day].expiry)
            while len(self._c) > 3:
                self._c.popitem(last=False)
        return self._c[day]

    def expiries(self, day):
        return sorted(self._contracts(day).expiry.unique())

    def view(self, day, expiries):
        c = self._contracts(day)
        c = c[c.expiry.isin(expiries)]
        if c.empty:
            raise KeyError(f"{self.root} {day.date()}: no contracts for the open expiries")
        base, s = self.store.base / self.root, f"{day:%Y%m%d}"
        q = pd.concat([pd.read_parquet(base / f"q_{s}.parquet", filters=[("cid", ">=", int(g.cid.min())), ("cid", "<=", int(g.cid.max()))])
                       for _, g in c.groupby("expiry")]).drop_duplicates(["cid", "m"])
        f = pd.read_parquet(base / f"f_{s}.parquet")
        dt = int(c.dte.max())
        return MinuteView(build_session(self.root, day, c, q, f[f.dte.isin(c.dte.unique())], self.store.close(self.root).loc[day], dt), day)

    def ranges(self) -> pd.Series:
        """(high - low) / level of the 0DTE (else nearest) forward from 10:01 to 15:50, by day"""
        f = self.store.base / self.root / "_ranges.parquet"
        days = self.days()
        have = pd.read_parquet(f).iloc[:, 0] if f.exists() else pd.Series(dtype=float)
        todo = [d for d in days if d not in have.index]
        if todo:
            new = {}
            for d in todo:
                x = pd.read_parquet(self.store.base / self.root / f"f_{d:%Y%m%d}.parquet")
                x = x[(x.dte == x.dte.min()) & x.m.between(31, min(380, close_minute(d) - 10))].F
                new[d] = float((x.max() - x.min()) / x.iloc[0]) if len(x) else np.nan
            have = pd.concat([have, pd.Series(new)]).sort_index()
            have.to_frame("range").to_parquet(f)
        return have.reindex(days)


def smile_iv(p, x):
    """implied vol at x = ln(K/F)/sqrt(T): a + b x + left/right curvature, flat outside the fitted strikes"""
    x = np.clip(x, p["xlo"], p["xhi"])
    return np.maximum(p["a"] + p["b"] * x + np.where(x < 0, p["cl"], p["cr"]) * x * x, 0.02)


class HalfSpread:
    """measured half-spread (points) by days to expiry and option price; tick floor 0.025"""

    def __init__(self, table: dict | None):
        self.t = table

    def __call__(self, dte, mid):
        mid = np.asarray(mid, float)
        if not self.t:
            return np.maximum(0.025, 0.02 * mid)
        d = self.t["dte"]
        row = self.t["half"][max(i for i, v in enumerate(d) if v <= dte)]
        return np.maximum(np.interp(mid, self.t["mid"], row), 0.025)


class HourView:
    entry_lag = 0

    def __init__(self, day, g, settle, spread, step, end):
        self.day, self.settle, self.spread, self.step, self.end = day, settle, spread, step, end
        self.m = np.arange(30, end + 1, 60)
        self.fit = {}
        for e, x in g.groupby("expiry"):
            self.fit[e] = x.set_index("m").reindex(self.m)

    def forward(self, e):
        return self.fit[e].F.to_numpy(float) if e in self.fit else np.full(len(self.m), np.nan)

    def _px(self, e, ty, K, j):
        p = self.fit[e].iloc[j]
        T = float(years_left(self.day, self.end, self.m[j], e))
        if not np.isfinite(p.F):
            return None
        intr = np.where(ty == "C", np.maximum(p.F - K, 0), np.maximum(K - p.F, 0))
        if T <= 1e-9:
            return intr, np.full(len(K), np.nan), np.sign(p.F - K)
        iv = smile_iv(p, np.log(K / p.F) / np.sqrt(T))
        g = bs_greeks(float(p.F), K, T, iv, 0.0, 0.0, ty)
        return np.maximum(bs_price(float(p.F), K, T, iv, 0.0, 0.0, ty), intr), iv, g["delta"]

    def chain(self, e, j):
        if e not in self.fit:
            return None
        p = self.fit[e].iloc[j]
        if not np.isfinite(p.F):
            return None
        K = np.arange(np.ceil(p.klo / self.step) * self.step, p.khi + 1e-9, self.step)      # only the strike range that traded
        if len(K) == 0:
            return None
        out = []
        for ty in ("C", "P"):
            t = np.full(len(K), ty)
            r = self._px(e, t, K, j)
            out.append(pd.DataFrame(dict(type=ty, strike=K, mid=r[0], iv=r[1], delta=r[2])))
        c = pd.concat(out, ignore_index=True)
        return c[c.mid >= 0.05]

    def path(self, legs):
        mid = np.full((len(legs), len(self.m)), np.nan)
        for i, (e, t, k) in enumerate(legs):
            if e in self.fit:
                for j in range(len(self.m)):
                    r = self._px(e, np.array([t]), np.array([k], float), j)
                    if r is not None:
                        mid[i, j] = r[0][0]
        hs = np.array([np.minimum(self.spread((e - self.day).days, mid[i]), np.where(np.isfinite(mid[i]), np.maximum(mid[i], 0.025), np.nan)) for i, (e, _, _) in enumerate(legs)])
        return mid, hs


class HourSource:
    kind = "hour"
    label = "hourly trades, smile fit"

    def __init__(self, base: str, root: str, market: str, open_reserved: bool = False):
        self.base, self.root = Path(base), root
        x = pd.read_parquet(self.base / f"smile_{root}.parquet")
        r = self.base / "RESERVED.json"
        if r.exists() and not open_reserved:
            x = x[x.day < pd.Timestamp(json.loads(r.read_text())["from"])]
        self.close = pd.read_csv(Path(market) / f"{'SPX' if root == 'SPXW' else root}.csv", parse_dates=["Date"]).set_index("Date").Close
        x = x[x.day.isin(self.close.index)]
        self.g = {d: v for d, v in x.groupby("day")}
        self._days = sorted(self.g)
        f = self.base / f"half_spread_{root}.json"
        self.spread = HalfSpread(json.loads(f.read_text()) if f.exists() else None)

    def days(self):
        return self._days

    def expiries(self, day):
        return sorted(self.g[day].expiry.unique())

    def view(self, day, expiries):
        g = self.g[day]
        g = g[g.expiry.isin(expiries)]
        if g.empty:
            raise KeyError(f"{self.root} {day.date()}: no trades in the open expiries")
        end = int(g.end.iloc[0])
        return HourView(day, g, float(self.close.loc[day]), self.spread, 5.0, end)

    def ranges(self):
        r = {}
        for d, g in self.g.items():
            x = g[g.expiry == g.expiry.min()].F.dropna()
            r[d] = float((x.max() - x.min()) / x.iloc[0]) if len(x) > 3 else np.nan
        return pd.Series(r)


def calmest(source, n: int):
    """first and last day of the n-day stretch with the smallest average intraday range (chosen with hindsight)"""
    v = source.ranges().dropna().rolling(n).mean()
    if v.notna().sum() == 0:
        raise ValueError(f"fewer than {n} days of data")
    i = v.index.get_loc(v.idxmin())
    return v.index[i - n + 1], v.index[i], float(v.min())
