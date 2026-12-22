"""Example signal and relative-value strategies for optbt.rv.engine, plus the registry the web tab reads.

A strategy is any object with `roots` (list of underlyings) and `on_close(ctx) -> list[Leg] | None`, where None keeps
the current targets and [] goes flat. It must use only `ctx` (today's close) and its own stored history.
Sizing is in vega: `vega_bp` = dollars of vega per vol point per leg as a fraction of NAV (20 bp of $1M = $2,000 per vol point).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from optbt.rv.engine import Context, Leg

REGISTRY: dict[str, type] = {}


def register(cls):
    REGISTRY[cls.key] = cls
    return cls


class _Base:
    key = ""
    title = ""
    kind = "signal"  # 'signal' or 'rv'
    description = ""
    params: dict = {}  # name -> (default, help)

    def __init__(self, **kw):
        unknown = set(kw) - set(self.params)
        if unknown:
            raise ValueError(f"{self.key}: unknown params {sorted(unknown)}")
        self.p = {k: type(v[0])(kw[k]) if k in kw and not isinstance(v[0], list) else kw.get(k, v[0])
                  for k, v in self.params.items()}
        d = [v for k, v in self.p.items() if "dte" in k and isinstance(v, (int, float))]
        self.max_td = int(max(d) * 5 / 7) + 25 if d else None  # longest tenor to load, trading days (None = all)
        self.state = 0          # +1 / -1 / 0: side of the current trade
        self.held_expiry = {}   # root -> expiry of the current straddle

    # sizing / building blocks ------------------------------------------------------------------------------
    def _straddle_legs(self, ctx: Context, root: str, dte: int, sign: float, tag: str, vega_usd: float):
        s = ctx.straddle(root, dte, min_td=2)
        if s is None:
            return None
        c, p = s
        v = (c.vega + p.vega) * 100.0 / 100.0  # $ per vol point per straddle
        if not np.isfinite(v) or v <= 0:
            return None
        n = round(vega_usd / v)
        if n < 1:
            return None
        self.held_expiry[(root, tag)] = c.expiry
        return [ctx.leg(c, sign * n, tag), ctx.leg(p, sign * n, tag)]

    def _keep(self, ctx: Context) -> list[Leg]:
        """Current positions as legs (to hold through a day without a decision)."""
        return [Leg(k[0], k[1], k[2], k[3], q, "") for k, q in ctx.positions.items()]

    def _needs_roll(self, ctx: Context, roll_dte: int) -> bool:
        return any((e - ctx.day).days < roll_dte for e in self.held_expiry.values())


def _z(hist: deque, x: float, min_n: int) -> float:
    if len(hist) < min_n:
        return np.nan
    a = np.asarray(hist)
    sd = a.std(ddof=1)
    return (x - a.mean()) / sd if sd > 0 else np.nan


@register
class CrossAssetVolRV(_Base):
    key = "xasset_vol_rv"
    title = "Cross-asset vol RV (A vs B ATM straddles)"
    kind = "rv"
    description = ("Signal z = z-score of ln(IV_A / IV_B) at the target DTE over the lookback (past closes only). "
                   "z > z_in: A vol rich, sell A straddle and buy B straddle, vega-matched; z < -z_in: the reverse; "
                   "|z| < z_out: flat. Straddles roll when DTE < roll_dte. Delta-hedged by the engine.")
    params = dict(roots=(["QQQ", "SPY"], "two underlyings A,B"), dte=(30, "target calendar DTE"),
                  lookback=(126, "z-score window, sessions"), z_in=(1.0, "entry |z|"), z_out=(0.25, "exit |z|"),
                  roll_dte=(10, "roll when DTE below"), vega_bp=(20.0, "vega per leg, bp of NAV per vol point"))

    def __init__(self, **kw):
        super().__init__(**kw)
        r = self.p["roots"]
        self.roots = [s.strip().upper() for s in (r.split(",") if isinstance(r, str) else r)]
        if len(self.roots) != 2:
            raise ValueError("xasset_vol_rv needs exactly two roots")
        self.hist = deque(maxlen=int(self.p["lookback"]))

    def on_close(self, ctx):
        a, b = self.roots
        ia, ib = ctx.atm_iv(a, self.p["dte"]), ctx.atm_iv(b, self.p["dte"])
        if not (np.isfinite(ia) and np.isfinite(ib) and ia > 0 and ib > 0):
            return None
        x = np.log(ia / ib)
        z = _z(self.hist, x, max(20, int(self.p["lookback"]) // 2))
        self.hist.append(x)
        if not np.isfinite(z):
            return None
        want = -1 if z > self.p["z_in"] else 1 if z < -self.p["z_in"] else 0 if abs(z) < self.p["z_out"] else self.state
        if want == self.state and not (want and self._needs_roll(ctx, self.p["roll_dte"])):
            return None
        self.state, self.held_expiry = want, {}
        if want == 0:
            return []
        v = self.p["vega_bp"] / 1e4 * ctx.nav
        la = self._straddle_legs(ctx, a, self.p["dte"], want, f"{a} straddle", v)
        lb = self._straddle_legs(ctx, b, self.p["dte"], -want, f"{b} straddle", v)
        if la is None or lb is None:
            self.state = 0
            return []
        return la + lb


@register
class TermStructureRV(_Base):
    key = "term_rv"
    title = "Term-structure RV (front vs back straddles, one underlying)"
    kind = "rv"
    description = ("Signal z = z-score of ln(IV_front / IV_back) over the lookback. z > z_in: front rich, sell the "
                   "front straddle and buy the back straddle vega-matched; z < -z_in: the reverse; |z| < z_out: flat. "
                   "Rolls when the front DTE < roll_dte. Delta-hedged by the engine.")
    params = dict(root=("SPY", "underlying"), front_dte=(30, "front DTE"), back_dte=(91, "back DTE"),
                  lookback=(126, "z-score window"), z_in=(1.0, "entry |z|"), z_out=(0.25, "exit |z|"),
                  roll_dte=(10, "roll when front DTE below"), vega_bp=(20.0, "vega per leg, bp of NAV per vol point"))

    def __init__(self, **kw):
        super().__init__(**kw)
        self.roots = [str(self.p["root"]).upper()]
        self.hist = deque(maxlen=int(self.p["lookback"]))

    def on_close(self, ctx):
        r = self.roots[0]
        f, b = ctx.atm_iv(r, self.p["front_dte"]), ctx.atm_iv(r, self.p["back_dte"])
        if not (np.isfinite(f) and np.isfinite(b) and f > 0 and b > 0):
            return None
        x = np.log(f / b)
        z = _z(self.hist, x, max(20, int(self.p["lookback"]) // 2))
        self.hist.append(x)
        if not np.isfinite(z):
            return None
        want = -1 if z > self.p["z_in"] else 1 if z < -self.p["z_in"] else 0 if abs(z) < self.p["z_out"] else self.state
        roll = want and any((e - ctx.day).days < self.p["roll_dte"] for (rt, tg), e in self.held_expiry.items()
                            if tg == "front")
        if want == self.state and not roll:
            return None
        self.state, self.held_expiry = want, {}
        if want == 0:
            return []
        v = self.p["vega_bp"] / 1e4 * ctx.nav
        lf = self._straddle_legs(ctx, r, self.p["front_dte"], want, "front", v)
        lb = self._straddle_legs(ctx, r, self.p["back_dte"], -want, "back", v)
        if lf is None or lb is None or lf[0].expiry == lb[0].expiry:
            self.state = 0
            return []
        return lf + lb


@register
class VRPShortStraddle(_Base):
    key = "vrp_straddle"
    title = "VRP: short ATM straddle when implied > realized"
    kind = "signal"
    description = ("Signal = IV(dte) - realized vol over rv_window sessions (close-to-close of the spot proxy), in "
                   "vol points. Sell a vega-sized ATM straddle when the spread > entry; buy back when it falls below "
                   "exit; roll when DTE < roll_dte. Delta-hedged by the engine.")
    params = dict(root=("SPY", "underlying"), dte=(30, "target DTE"), rv_window=(20, "realized-vol window"),
                  entry=(4.0, "enter when IV - RV above (vol pts)"), exit=(0.0, "exit when below (vol pts)"),
                  roll_dte=(10, "roll when DTE below"), vega_bp=(20.0, "vega, bp of NAV per vol point"))

    def __init__(self, **kw):
        super().__init__(**kw)
        self.roots = [str(self.p["root"]).upper()]
        self.spots = deque(maxlen=int(self.p["rv_window"]) + 1)

    def on_close(self, ctx):
        r = self.roots[0]
        s = ctx.spot(r)
        if np.isfinite(s):
            self.spots.append(s)
        iv = ctx.atm_iv(r, self.p["dte"])
        if len(self.spots) <= self.p["rv_window"] or not np.isfinite(iv):
            return None
        rv = float(np.std(np.diff(np.log(np.asarray(self.spots))), ddof=1) * np.sqrt(252))
        spread = 100 * (iv - rv)
        want = 1 if spread > self.p["entry"] else 0 if spread < self.p["exit"] else self.state
        if want == self.state and not (want and self._needs_roll(ctx, self.p["roll_dte"])):
            return None
        self.state, self.held_expiry = want, {}
        if want == 0:
            return []
        legs = self._straddle_legs(ctx, r, self.p["dte"], -1, f"{r} short straddle", self.p["vega_bp"] / 1e4 * ctx.nav)
        if legs is None:
            self.state = 0
            return []
        return legs


def describe() -> list[dict]:
    return [dict(key=c.key, title=c.title, kind=c.kind, description=c.description,
                 params={k: dict(default=v[0], help=v[1]) for k, v in c.params.items()}) for c in REGISTRY.values()]


def make(key: str, params: dict):
    if key not in REGISTRY:
        raise KeyError(f"unknown strategy {key!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key](**params)
