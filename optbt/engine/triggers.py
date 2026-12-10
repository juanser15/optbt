"""Lock-in triggers and re-strikes. Everything is read at calendar position i (no later data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.engine.state import Book
from optbt.spec.rules import DeltaTrigger, GainTrigger, MinResetGap, NoResetBelowDTE, VolTrigger

DEFAULT_MIN_RESTRIKE_DTE = 10


def gates_open(state, book: Book, i: int, rules) -> bool:
    day = int(state.day_n[i])
    for r in rules:
        if isinstance(r, NoResetBelowDTE) and book.exp_n - day < r.days:
            return False
        if isinstance(r, MinResetGap) and state.last_reset is not None and day - state.last_reset < r.days:
            return False
    return True


def evaluate_triggers(state, ts_i: int, rules, signals, book: Book | None = None, value: float | None = None) -> str | None:
    """Return "delta" | "gain" | "vol" for the first rule that fires at calendar position ts_i, else None.
    `signals` is the signal row as of ts_i (or None)."""
    book = state.book if book is None else book
    if book is None or book.settled or not gates_open(state, book, ts_i, rules):
        return None
    v = book.value(ts_i) if value is None else value
    for r in rules:
        if isinstance(r, DeltaTrigger):
            for p in book.legs:
                if p.type == "P" and p.qty > 0 and p.target is not None and (
                        r.max_target_abs is None or abs(p.target) <= r.max_target_abs):
                    dl = p.field("delta", ts_i)
                    if np.isfinite(dl) and abs(dl) >= abs(p.target) + r.add:
                        return "delta"
        elif isinstance(r, GainTrigger):
            if book.entry_val > 0 and v - book.entry_val >= (r.mult - 1.0) * book.entry_val:
                return "gain"
        elif isinstance(r, VolTrigger):
            if (signals is not None and r.signal in signals and np.isfinite(signals[r.signal])
                    and signals[r.signal] > r.above and book.entry_val > 0 and v >= r.min_gain_mult * book.entry_val):
                return "vol"
    return None


def restrike(state, ts_i: int, book: Book | None = None) -> Book | None:
    """Re-open the strategy's legs at their target deltas on the same expiry, keeping each leg's quantity
    (zero-premium legs re-solve their ratio). Returns the new book, or None after logging `restrike_skipped`
    when the expiry is too close or a leg has no two-sided quote."""
    book = state.book if book is None else book
    min_dte = next((r.days for r in state.s.rules if isinstance(r, NoResetBelowDTE)), DEFAULT_MIN_RESTRIKE_DTE)
    if book.exp_n - int(state.day_n[ts_i]) < min_dte:
        state.event(ts_i, "restrike_skipped", f"{book.expiry}: DTE < {min_dte}")
        return None
    legs = book.meta.get("spec_legs", state.s.legs)  # the structure this book was opened with
    keep = {p.spec_i: p.qty for p in book.legs}
    qty = [None if isinstance(lg.qty, str) else keep.get(j) for j, lg in enumerate(legs)]
    new = state.open_book(ts_i, book.expiry, legs=legs, qty_override=qty)
    if new is None:
        state.event(ts_i, "restrike_skipped", f"{book.expiry}: no two-sided quote for a target leg")
        return None
    new.notional = book.notional
    return new
