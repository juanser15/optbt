"""Run output."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

DAILY_COLS = ("opt_pnl", "opt_cost", "stk_pnl", "stk_cost", "pnl", "notional", "ret", "opt_value")
LEDGER_COLS = ("ts", "expiry", "type", "strike", "qty", "price", "spr", "cost", "reason", "stale")
EVENT_COLS = ("ts", "kind", "detail")


@dataclass
class RunResult:
    """daily: one row per clock snapshot from the first roll ($; ret = pnl / notional, notional = 100 x spot at entry).
    ledger: every option trade (qty in contracts, + = buy; price = fill per share; cost in $; stale = calendar steps
    the quote was carried, 0 = fresh; opens are always fresh).
    events: rolls, skips, triggers, settlements, flags. qa: data-quality counters. meta: provenance."""
    daily: pd.DataFrame
    ledger: pd.DataFrame
    events: pd.DataFrame
    qa: dict
    meta: dict
    extra: dict = field(default_factory=dict)
