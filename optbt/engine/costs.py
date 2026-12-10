"""Transaction costs in $. Option qty in contracts (x100 shares), spreads per share."""
from __future__ import annotations

import math

from optbt.spec.strategy import Costs


def option_cost(qty: float, spr: float, costs: Costs) -> float:
    """abs(qty) * (100 * spread_frac * spr + per_contract); an unknown (NaN) spread costs commission only."""
    s = spr if (spr is not None and math.isfinite(spr)) else 0.0
    return abs(qty) * (100.0 * costs.spread_frac * s + costs.per_contract)


def stock_cost(dshares: float, spot_spread: float, costs: Costs) -> float:
    half = spot_spread / 2.0 if costs.stock_half_spread else 0.0
    return abs(dshares) * (half + costs.stock_per_share)
