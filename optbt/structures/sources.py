"""Price sources for the structure engine.

MinuteSource   consolidated 1-minute bid/ask (MinuteStore). Mid = (bid + ask) / 2, half-spread = (ask - bid) / 2, quotes at most 5 min old.
QuoteHourSource  hourly bid/ask snapshots (Cboe, March 2012 to August 2023; tools/build_cboe_hours.py), PM-settled SPXW and AM-settled SPX.
HourSource     hourly TRADE bars: no bid/ask in this set. For every expiry and hour a forward and a smooth smile are fitted
               to the hour's trades (tools/build_hour_smiles.py); prices come from that fit, half-spreads from tables measured on
               real quotes of the same year (2012-2023 Cboe; the 2026 table for 2024 on). Grid points are the hour ends 10:00 .. 16:00."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.intraday.data import MinuteStore, build_session, close_minute, read_quotes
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

    def tau(self, e):
        return years_left(self.day, self.s.end, self.m, e)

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

    def settlement(self, expiry) -> float:
        return float(self.store.close(self.root).get(expiry, np.nan))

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
        q = pd.concat([read_quotes(base / f"q_{s}.parquet", g.cid.min(), g.cid.max())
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
    """measured half-spread (points) by days to expiry and option price; tick floor 0.025. Table: dte, mid, half, and optionally
    years = {"2013": half, ...}: a year listed there uses its own numbers, any other year the general one"""

    def __init__(self, table: dict | None):
        self.t = table

    def __call__(self, dte, mid, year=None):
        mid = np.asarray(mid, float)
        if not self.t:
            return np.maximum(0.025, 0.02 * mid)
        d = self.t["dte"]
        half = self.t.get("years", {}).get(str(year), self.t["half"])
        row = half[max(i for i, v in enumerate(d) if v <= dte)]
        return np.maximum(np.interp(mid, self.t["mid"], row), 0.025)


class HourView:
    entry_lag = 0

    def __init__(self, day, g, settle, spread, step, end, knots=None):
        self.knots = knots or {}
        self.day, self.settle, self.spread, self.step, self.end = day, settle, spread, step, end
        self.m = np.arange(30, end + 1, 60)
        self.fit = {}
        for e, x in g.groupby("expiry"):
            self.fit[e] = x.set_index("m").reindex(self.m)

    def forward(self, e):
        return self.fit[e].F.to_numpy(float) if e in self.fit else np.full(len(self.m), np.nan)

    def tau(self, e):
        return years_left(self.day, self.end, self.m, e)

    def _px(self, e, ty, K, j):
        p = self.fit[e].iloc[j]
        T = float(years_left(self.day, self.end, self.m[j], e))
        if not np.isfinite(p.F):
            return None
        intr = np.where(ty == "C", np.maximum(p.F - K, 0), np.maximum(K - p.F, 0))
        if T <= 1e-9:
            return intr, np.full(len(K), np.nan), np.sign(p.F - K)
        iv = smile_iv(p, np.log(K / p.F) / np.sqrt(T))
        q = self.knots.get((e, int(self.m[j])))
        if q is not None:                                                # inside the traded strikes: the trades themselves, smoothed
            iv = np.where((K >= q[0][0]) & (K <= q[0][-1]), np.interp(K, q[0], q[1]), iv)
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
        hs = np.array([np.minimum(self.spread((e - self.day).days, mid[i], self.day.year), np.where(np.isfinite(mid[i]), np.maximum(mid[i], 0.025), np.nan)) for i, (e, _, _) in enumerate(legs)])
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
        f = self.base / f"knots_{root}.parquet"
        self.kn = {}
        if f.exists():
            k = pd.read_parquet(f)
            k = k[k.day.isin(self.g)]                                    # reserved days stay out here too
            i = np.flatnonzero(np.r_[True, k.day.to_numpy()[1:] != k.day.to_numpy()[:-1]])
            self.kn = {k.day.iloc[a]: k.iloc[a:b] for a, b in zip(i, np.r_[i[1:], len(k)])}
        f = self.base / f"half_spread_{root}.json"
        self.spread = HalfSpread(json.loads(f.read_text()) if f.exists() else None)

    def days(self):
        return self._days

    def settlement(self, expiry) -> float:
        return float(self.close.get(expiry, np.nan))

    def expiries(self, day):
        return sorted(self.g[day].expiry.unique())

    def view(self, day, expiries):
        g = self.g[day]
        g = g[g.expiry.isin(expiries)]
        if g.empty:
            raise KeyError(f"{self.root} {day.date()}: no trades in the open expiries")
        end = int(g.end.iloc[0])
        k = self.kn.get(day)
        kn = {}
        if k is not None:
            k = k[k.expiry.isin(expiries)]
            kn = {(e, int(m)): (v.strike.to_numpy(float), v.iv.to_numpy(float)) for (e, m), v in k.groupby(["expiry", "m"])}
        return HourView(day, g, float(self.close.loc[day]), self.spread, 5.0, end, kn)

    def ranges(self):
        r = {}
        for d, g in self.g.items():
            x = g[g.expiry == g.expiry.min()].F.dropna()
            r[d] = float((x.max() - x.min()) / x.iloc[0]) if len(x) > 3 else np.nan
        return pd.Series(r)


def unpack(x):
    """undo tools/trim_cboe_store.py: first bid + bid changes (d) + widths (w) -> bids and asks in cents"""
    if "w0" not in x:
        return x
    for j in range(1, 7):
        x[f"b{j}"] = x[f"b{j - 1}"] + x[f"d{j}"]
    for j in range(7):
        x[f"a{j}"] = x[f"b{j}"] + x[f"w{j}"]
    return x


class QuoteView:
    entry_lag = 0

    def __init__(self, day, g, F, settle, end, am):
        self.day, self.settle, self.end, self.am = day, settle, end, am
        self.m = np.array([60, 120, 180, 240, 300, 360, 390] if end == 390 else [60, 120, 180, 210])
        n = len(self.m)
        self.F = {e: np.asarray(r, float)[:n] for e, r in F.items()}
        b, a = (g[[f"{c}{j}" for j in range(n)]].to_numpy(float) / 100 for c in "ba")
        ok = (a > 0) & (b >= 0) & (a >= b)
        dead = (g.expiry == day).to_numpy()
        ok[dead, 0 if am else n - 1:] = False                            # AM: gone on the settlement day; PM: stops trading at the close
        self.b, self.a = np.where(ok, b, np.nan), np.where(ok, a, np.nan)
        self.k, self.ty, self.e = g.strike.to_numpy(float), g["type"].to_numpy(), g.expiry.to_numpy()
        self.ix = {x: i for i, x in enumerate(zip(g.expiry, self.ty, self.k))}

    def forward(self, e):
        return self.F.get(e, np.full(len(self.m), np.nan))

    def left(self, e, j):
        """years to the settlement: the close for PM, the open of the settlement day for AM contracts"""
        return float(self.tau(e)[j])

    def tau(self, e):
        return years_left(self.day, self.end, self.m, e) - (1 / 252.0 if self.am else 0.0)

    def chain(self, e, j):
        b, a = self.b[:, j], self.a[:, j]
        ix = np.where((self.e == np.datetime64(e)) & (b > 0))[0]
        F, T = self.forward(e)[j], self.left(e, j)
        if len(ix) == 0 or not np.isfinite(F) or T <= 0:
            return None
        mid, k, ty = (a[ix] + b[ix]) / 2, self.k[ix], self.ty[ix]
        iv = implied_vol(mid, F, k, T, 0.0, 0.0, ty)
        dl = bs_greeks(F, k, T, np.where(np.isfinite(iv), iv, 0.2), 0.0, 0.0, ty)["delta"]
        return pd.DataFrame(dict(type=ty, strike=k, mid=mid, iv=iv, delta=np.where(np.isfinite(iv), dl, np.nan)))

    def path(self, legs):
        x = [self.ix.get((e, t, float(k))) for e, t, k in legs]
        nan = np.full(len(self.m), np.nan)
        b, a = (np.array([v[i] if i is not None else nan for i in x]) for v in (self.b, self.a))
        return (a + b) / 2, (a - b) / 2


class QuoteHourSource:
    kind = "quotes"

    def __init__(self, base: str, root: str, market: str):
        self.base, self.root, self.am = Path(base), root, root == "SPX"
        self.label = "hourly bid/ask, " + ("monthly, morning settlement" if self.am else "weekly and daily expiries")
        c = pd.read_csv(Path(market) / "SPX.csv", parse_dates=["Date"]).set_index("Date").Close
        self.settle = pd.read_csv(Path(market) / "SET.csv", parse_dates=["DATE"]).set_index("DATE").SET if self.am else c
        f = pd.read_parquet(self.base / f"{root}_fwd.parquet")
        self.fw = {d: g for d, g in f[f.day.isin(c.index) & f.day.isin(self.settle.index)].groupby("day")}
        self._days, self._c = sorted(self.fw), OrderedDict()

    def days(self):
        return self._days

    def settlement(self, expiry) -> float:
        return float(self.settle.get(expiry, np.nan))

    def expiries(self, day):
        e = sorted(self.fw[day].expiry.unique())
        return [x for x in e if x > day] if self.am else e

    def _month(self, day):
        k = f"{day:%Y-%m}"
        if k not in self._c:
            x = unpack(pd.read_parquet(self.base / self.root / f"{k}.parquet"))
            self._c[k] = {d: g for d, g in x.groupby("day")}
            while len(self._c) > 2:
                self._c.popitem(last=False)
        return self._c[k]

    def view(self, day, expiries):
        f = self.fw[day]
        g = self._month(day)[day]
        g = g[g.expiry.isin(expiries)]
        if g.empty and not (self.am and day in expiries):
            raise KeyError(f"{self.root} {day.date()}: no quotes for the open expiries")
        F = {r[0]: r[1:] for r in f[["expiry"] + [f"F{j}" for j in range(7)]].itertuples(index=False, name=None)}
        return QuoteView(day, g, F, float(self.settle.loc[day]), int(f.end.iloc[0]), self.am)

    def ranges(self):
        r = {}
        for d, f in self.fw.items():
            x = f.loc[f.expiry.idxmin(), [f"F{j}" for j in range(6)]].astype(float).dropna()
            r[d] = float((x.max() - x.min()) / x.iloc[0]) if len(x) > 3 else np.nan
        return pd.Series(r)


def calmest(source, n: int):
    """first and last day of the n-day stretch with the smallest average intraday range (chosen with hindsight)"""
    v = source.ranges().dropna().rolling(n).mean()
    if v.notna().sum() == 0:
        raise ValueError(f"fewer than {n} days of data")
    i = v.index.get_loc(v.idxmin())
    return v.index[i - n + 1], v.index[i], float(v.min())
