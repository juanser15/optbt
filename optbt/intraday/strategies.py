"""Intraday example strategies. A strategy has `root`, `max_dte`, `flat_by` (minute after 09:30), `hedge_every` (minutes,
0 = none), `active(m)` and `on_minute(ctx) -> {contract index: target contracts} | None` (None keeps, {} goes flat)."""
from __future__ import annotations

import numpy as np

from optbt.intraday.engine import MULT, YEAR_MIN

REGISTRY: dict[str, type] = {}


def register(cls):
    REGISTRY[cls.key] = cls
    return cls


def hhmm(x) -> int:
    """'10:00' -> minutes after 09:30"""
    h, m = str(x).split(":")
    return int(h) * 60 + int(m) - 570


class Base:
    key = title = description = ""
    kind = "intraday"
    params: dict = {}

    def __init__(self, **kw):
        bad = set(kw) - set(self.params)
        if bad:
            raise ValueError(f"{self.key}: unknown params {sorted(bad)}")
        self.p = {k: type(v[0])(kw.get(k, v[0])) for k, v in self.params.items()}
        self.root = self.p["root"].upper()
        self.roots = [self.root]
        self.max_dte = 0
        self.flat_by = hhmm(self.p["exit"])
        self.hedge_every = self.p.get("hedge_every", 0)

    def new_session(self, root, day): pass
    def end_session(self, s, past): pass
    def active(self, m): return True

    def lots(self, ctx, F) -> int:
        return int(self.p["notional"] * ctx.nav / (MULT * F))


@register
class ZeroDTEPremium(Base):
    key = "zdte_short"
    title = "0DTE: sell a straddle or strangle, optional wings and stop"
    description = ("Every day at the entry time sell the same-day call and put nearest the target delta (0.5 = at the money). "
                   "Wings > 0 buy a further call and put that many percent of spot away (iron fly / condor). Buy everything back "
                   "when the package costs `stop` times the premium received, or at the exit time.")
    params = dict(root=("SPY", "underlying"), entry=("10:00", "entry time, New York"), exit=("15:50", "exit time"),
                  delta=(0.5, "target |delta| of the shorts"), wings=(1.0, "wing distance, % of spot; 0 = naked"),
                  stop=(2.0, "stop: cost to close / premium; 0 = none"), notional=(1.0, "notional / NAV"),
                  hedge_every=(0, "delta hedge every n minutes; 0 = none"))

    def active(self, m): return m >= hhmm(self.p["entry"])

    def on_minute(self, ctx):
        st = ctx.state
        if "legs" in st:
            if self.p["stop"] <= 0 or st.get("out"):
                return None
            v = sum(q * (ctx.ask(i) if q < 0 else ctx.bid(i)) for i, q in st["legs"].items())
            if all(ctx.ask(i) > 0 for i in st["legs"]) and -v >= self.p["stop"] * st["credit"]:
                st["out"] = True
                return {}
            return None
        if ctx.m > hhmm(self.p["entry"]) + 5:
            return None
        c, F = ctx.chain(0), ctx.forward(0)
        c = c[(c.age <= 5) & c.delta.notna()]
        n = self.lots(ctx, F) if np.isfinite(F) else 0
        if n < 1 or c["type"].nunique() < 2:
            return None
        legs, credit = {}, 0.0
        for ty, sg in (("C", 1), ("P", -1)):
            x = c[c["type"] == ty]
            if self.p["delta"] >= 0.5:
                i = (x.strike - F).abs().idxmin()
            else:
                i = (x.delta.abs() - self.p["delta"]).abs().idxmin()
            legs[i] = -n; credit += x.bid[i]
            if self.p["wings"] > 0:
                w = (x.strike - (x.strike[i] + sg * self.p["wings"] / 100 * F)).abs().idxmin()
                if w == i:
                    return None
                legs[w] = n; credit -= x.ask[w]
        if credit <= 0:
            return None
        st["legs"] = {i: q / n for i, q in legs.items()}; st["credit"] = credit
        return legs


@register
class GammaScalp(Base):
    key = "gamma_scalp"
    title = "Gamma scalp: realized vs implied, same-day straddle"
    description = ("At each decision time compare realized vol of the forward since the open (5-minute returns) with the at-the-money "
                   "same-day implied vol. Ratio above `buy`: long the straddle, delta-hedged; below `sell`: short it, hedged; "
                   "otherwise flat. The straddle is re-struck when spot moves more than `restrike` % from its strike.")
    params = dict(root=("SPY", "underlying"), entry=("10:30", "first decision, New York"), exit=("15:45", "exit time"),
                  every=(30, "decision interval, minutes"), buy=(1.2, "buy vol when realized/implied above"),
                  sell=(0.8, "sell vol when below"), restrike=(0.5, "re-strike after a move of this % of spot"),
                  notional=(1.0, "notional / NAV"), hedge_every=(5, "delta hedge every n minutes"))

    def active(self, m): return m >= hhmm(self.p["entry"]) and (m - hhmm(self.p["entry"])) % self.p["every"] == 0

    def on_minute(self, ctx):
        f = ctx.forward_path(0)[1:]
        f = f[np.isfinite(f)][::-5][::-1]
        c, F, st = ctx.chain(0), ctx.forward(0), ctx.state
        c = c[(c.age <= 5) & c.iv.notna()]
        if len(f) < 7 or c.empty or not np.isfinite(F):
            return None
        rv = float(np.sqrt(np.mean(np.diff(np.log(f)) ** 2) * YEAR_MIN / 5))
        both = c.groupby("strike")["type"].nunique()
        ks = both.index[both == 2].to_numpy()
        if len(ks) == 0:
            return None
        k = ks[np.abs(ks - F).argmin()]
        x = c[c.strike == k]
        r = rv / float(x.iv.mean())
        side = 1 if r > self.p["buy"] else -1 if r < self.p["sell"] else 0
        if side == 0:
            st.update(side=0)
            return {}
        if side == st.get("side", 0) and abs(st["k"] / F - 1) * 100 <= self.p["restrike"]:
            return None
        n = self.lots(ctx, F)
        st.update(side=side, k=k)
        return {i: side * n for i in x.index}


def describe() -> list[dict]:
    return [dict(key=c.key, title=c.title, kind=c.kind, description=c.description,
                 params={k: dict(default=v[0], help=v[1]) for k, v in c.params.items()}) for c in REGISTRY.values()]


def make(key: str, params: dict):
    if key not in REGISTRY:
        raise KeyError(f"unknown intraday strategy {key!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key](**params)
