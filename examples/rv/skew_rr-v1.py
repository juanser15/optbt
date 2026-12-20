"""Template for your own Signals & RV strategy. Load it with:
    python -m optbt.cli web --multi DATA --rv-plugin examples/rv/skew_rr-v1.py

Skew signal: 25-delta risk reversal (IV call 25d - IV put 25d) of one name, z-scored over its own history.
Very negative z (puts unusually rich): sell the 25d put and buy the 25d call, vega-matched; the engine delta-hedges.
"""
from collections import deque

import numpy as np

from optbt.rv.strategies import _Base, _z, register


@register
class SkewRR(_Base):
    key = "skew_rr"
    title = "Skew: 25-delta risk reversal (template)"
    kind = "signal"
    description = ("z = z-score of (IV 25d call - IV 25d put) at the target DTE. z < -z_in: sell the 25d put, buy the "
                   "25d call, vega-matched; z > z_in: the reverse; |z| < z_out: flat. Roll below roll_dte.")
    params = dict(root=("SPY", "underlying"), dte=(30, "target DTE"), lookback=(126, "z window"),
                  z_in=(1.5, "entry |z|"), z_out=(0.25, "exit |z|"), roll_dte=(10, "roll below DTE"),
                  vega_bp=(20.0, "vega per leg, bp of NAV per vol point"))

    def __init__(self, **kw):
        super().__init__(**kw)
        self.roots = [str(self.p["root"]).upper()]
        self.hist = deque(maxlen=int(self.p["lookback"]))

    def on_close(self, ctx):
        r = self.roots[0]
        e = ctx.expiry(r, self.p["dte"], min_td=2)
        if e is None:
            return None
        c, p = ctx.pick(r, e, "C", delta=0.25), ctx.pick(r, e, "P", delta=0.25)
        if c is None or p is None:
            return None
        x = float(c.iv - p.iv)
        z = _z(self.hist, x, max(20, int(self.p["lookback"]) // 2))
        self.hist.append(x)
        if not np.isfinite(z):
            return None
        want = 1 if z < -self.p["z_in"] else -1 if z > self.p["z_in"] else 0 if abs(z) < self.p["z_out"] else self.state
        if want == self.state and not (want and self._needs_roll(ctx, self.p["roll_dte"])):
            return None
        self.state, self.held_expiry = want, {}
        if want == 0:
            return []
        v = self.p["vega_bp"] / 1e4 * ctx.nav
        nc, np_ = round(v / (c.vega)), round(v / (p.vega))  # vega per contract per vol point = vega/share * 100 / 100
        if nc < 1 or np_ < 1:
            self.state = 0
            return []
        self.held_expiry[(r, "rr")] = e
        return [ctx.leg(c, want * nc, "25d call"), ctx.leg(p, -want * np_, "25d put")]
