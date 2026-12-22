"""Size a run by account NAV (a "keep" is not a roll: the contracts stay as they are): at every roll hold frac x NAV of notional, keep those contracts until the next roll.

The engine runs the structure per 100 shares of notional at each roll. P&L and costs are linear in contracts, so the
dollar account is the unit run times a scale that changes only at rolls. At a roll snapshot the old book's P&L and
closing costs use the old scale; the new book's opening costs use the new one. The stock hedge is re-traded as
|h_new scale_new - h_old scale_old| at the unit run's own cost per share."""
from __future__ import annotations

import numpy as np
import pandas as pd


def nav_account(res, capital: float, frac: float = 1.0, whole: bool = False) -> pd.DataFrame:
    """RunResult -> frame per snapshot: nav, scale, pnl, costs, ret (pnl over the previous NAV; excess of cash).
    whole=True rounds the number of structures down to an integer (the unit structure must then have integer legs)."""
    if capital <= 0 or frac <= 0:
        raise ValueError("capital and frac must be positive")
    d = res.daily
    L = res.ledger
    rolls = set(res.events.loc[res.events.kind == "roll", "ts"])
    op = L[(L.reason == "open") & L.ts.isin(rolls)].groupby("ts").cost.sum().reindex(d.index).fillna(0.0).to_numpy()
    h = res.extra["hedge_shares"].reindex(d.index).fillna(0.0).to_numpy()
    dh = np.diff(np.r_[0.0, h])
    sc = d.stk_cost.to_numpy()
    unit = np.divide(sc, np.abs(dh), out=np.full(len(d), np.nan), where=np.abs(dh) > 1e-9)
    typical = np.nanmedian(unit) if np.isfinite(unit).any() else 0.0
    unit = np.where(np.isfinite(unit), unit, typical)
    opt, oc, st, no = (d[c].to_numpy() for c in ("opt_pnl", "opt_cost", "stk_pnl", "notional"))
    nav, scale, held, broke = float(capital), 0.0, 0.0, False
    out = np.empty((len(d), 5))
    for i, ts in enumerate(d.index):
        prev = nav
        pnl = scale * (opt[i] + st[i])
        cost = scale * (oc[i] - op[i])
        if ts in rolls and not broke:
            scale = frac * max(nav + pnl - cost, 0.0) / no[i]
            if whole:
                scale = float(np.floor(scale + 1e-9))
        cost += scale * op[i]
        cost += unit[i] * abs(h[i] * scale - held)
        held = h[i] * scale
        nav = prev + pnl - cost
        if nav <= 0 and not broke:
            broke, scale, held, nav = True, 0.0, 0.0, 0.0
        out[i] = nav, scale, pnl, cost, (nav / prev - 1.0 if prev > 0 else 0.0)
    f = pd.DataFrame(out, index=d.index, columns=["nav", "scale", "pnl", "cost", "ret"])
    f.attrs["exhausted"] = broke
    return f
