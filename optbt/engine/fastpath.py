"""Vectorized path for static strategies: per-leg unit aggregates (qty 1) built once, then any weights combine them.
Same semantics as the loop (rolls, skips, expiry settlement, costs, hedge); the loop stays the reference."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import _Run
from optbt.engine.result import LEDGER_COLS
from optbt.spec.strategy import Contracts, Strategy, _canon


@dataclass
class UnitAgg:
    pnl: np.ndarray          # (L, n) $ P&L of +1 contract of each leg
    cost: np.ndarray         # (L, n) $ cost of trading 1 contract of each leg
    delta: np.ndarray        # (L, n) shares of delta of +1 contract (0 when flat or settled)
    notional: np.ndarray     # (n,) 100 x spot at the open roll's entry
    trades: list             # (i, leg j, expiry, type, strike, sign, mid, spr, unit_cost, reason)
    events: list
    qa: dict
    flags: list              # per leg: [(i, detail)] where a short position would carry early-exercise risk
    stale: np.ndarray        # (L,) marks carried from an earlier quote
    stub: np.ndarray         # (L,) marks on a stub row
    first: int = 0
    extra: dict = field(default_factory=dict)


def _key(s: Strategy, market: MarketData, start, end, close_at_end) -> str:
    legs = [(l.type, l.delta, l.moneyness, l.strike) for l in s.legs]
    return json.dumps(_canon(dict(legs=legs, schedule=s.schedule, tenor=s.tenor, costs=s.costs, start=start, end=end,
                                  close=close_at_end, market=id(market), dv=market.data_version)),
                      sort_keys=True, default=str)


class _Static(_Run):
    def build(self) -> UnitAgg:
        L, n = len(self.s.legs), len(self.cal)
        pnl, cost, delta = np.zeros((L, n)), np.zeros((L, n)), np.zeros((L, n))
        stale, stub = np.zeros(L, np.int64), np.zeros(L, np.int64)
        flags = [[] for _ in range(L)]
        trades = []
        sf, pc = self.s.costs.spread_frac, self.s.costs.per_contract
        unit_qty = [1.0] * L
        R = self.rolls()
        held = None  # (book, i_last) of the open book
        div_idx = np.array(sorted(self.div_at), dtype=np.int64)

        def ucost(spr):
            return 100.0 * sf * (spr if np.isfinite(spr) else 0.0) + pc

        def close(book, i, reason):
            for j, p in enumerate(book.legs):
                k = p.series.at(i)
                spr = float(p.series.spr[k]) if k >= 0 else np.nan
                mid = float(p.series.mid[k]) if k >= 0 else np.nan
                cost[j, i] += ucost(spr)
                trades.append((i, j, p.expiry, p.type, p.strike, -1, mid, spr, ucost(spr), reason))

        for r, (i0, sexp) in enumerate(R):
            i1 = R[r + 1][0] if r + 1 < len(R) else self.i_end
            expiry = self.resolve_tenor(self.s.tenor, i0, sexp, None)
            book = self.open_book(i0, expiry, qty_override=unit_qty) if expiry else None
            if held is not None and not held.settled:
                close(held, i0, "close")
            held = None
            if book is None:
                self.event(i0, "skip_roll", f"no two-sided quote for a target leg on {expiry}")
                self.qa["skipped_rolls"] += 1
                continue
            for j, p in enumerate(book.legs):
                k = p.series.at(i0)
                spr, mid = float(p.series.spr[k]), float(p.series.mid[k])
                cost[j, i0] += ucost(spr)
                trades.append((i0, j, p.expiry, p.type, p.strike, +1, mid, spr, ucost(spr), "open"))
            self.event(i0, "roll", f"{expiry}")
            self.notional[i0] = book.notional
            # settlement index inside (i0, i1]
            i_set = max(book.i_expiry, i0 + 1) if book.i_expiry <= i1 else None
            last_marked = (i_set - 1) if i_set is not None else i1
            self.notional[i0 + 1:i1 + 1] = book.notional
            for j, p in enumerate(book.legs):
                cs, k0 = p.series, p.series.at(i0)
                kk = k0 + (last_marked - i0)
                m = cs.mid[k0:kk + 1] * 100.0
                pnl[j, i0 + 1:last_marked + 1] += np.diff(m)
                delta[j, i0:last_marked + 1] = cs.delta[k0:kk + 1] * 100.0
                stale[j] += int((cs.stale_days[k0:kk + 1] > 0).sum())
                stub[j] += int(cs.stub[k0:kk + 1].sum())
                seg = div_idx[(div_idx >= i0) & (div_idx <= last_marked)]
                if p.type == "C" and len(seg):
                    flags[j] += [(int(i), f"short ITM call {p.strike:g} {p.expiry} over ex-div")
                                 for i in seg[self.spot[seg] > p.strike]]
                if p.type == "P":
                    dte = (pd.Timestamp(book.expiry) - self.cal_days[i0:last_marked + 1]).days.values
                    hit = np.flatnonzero((dte <= 7) & (p.strike > 1.05 * self.spot[i0:last_marked + 1])) + i0
                    flags[j] += [(int(i), f"short deep ITM put {p.strike:g} {p.expiry} near expiry") for i in hit]
                if i_set is not None:
                    S = self.spot[i_set]
                    intr = max(p.strike - S, 0.0) if p.type == "P" else max(S - p.strike, 0.0)
                    pnl[j, i_set] += 100.0 * intr - m[-1]
                    delta[j, i_set:i1 + 1] = 0.0
                    trades.append((i_set, j, p.expiry, p.type, p.strike, -1, intr, 0.0, 0.0, "expiry"))
            if i_set is not None:
                book.settled = True
                self.event(i_set, "expiry_settle", f"{book.expiry} S={self.spot[i_set]:.4f}")
                self.qa["expiry_settles"] += 1
            held = book
        if self.close_at_end and held is not None and not held.settled:
            close(held, self.i_end, "close")
        return UnitAgg(pnl, cost, delta, self.notional.copy(), trades, list(self.events), dict(self.qa),
                       flags, stale, stub)

    def combine(self, U: UnitAgg) -> object:
        q = np.array([float(l.qty) * self.s.sizing.n for l in self.s.legs])
        self.opt_pnl = q @ U.pnl
        self.opt_cost = np.abs(q) @ U.cost
        self.book_delta = q @ U.delta
        self.notional = U.notional.copy()
        self.events = list(U.events)
        self.qa.update({k: v for k, v in U.qa.items() if k in ("skipped_rolls", "expiry_settles")})
        self.qa["stale_marks"], self.qa["stub_marks"] = int(U.stale.sum()), int(U.stub.sum())
        fl = [(self.cal[i], "early_exercise_risk", d) for j in range(len(q)) if q[j] < 0 for i, d in U.flags[j]]
        self.events = sorted(self.events + fl, key=lambda e: (pd.Timestamp(e[0]) if pd.notna(e[0]) else pd.Timestamp.min))
        self.qa["early_exercise_flags"] = len(fl)
        sf = self.s.costs.spread_frac
        self.ledger = [(self.cal[i], e, t, k, sg * q[j], mid + np.sign(sg * q[j]) * sf * (spr if np.isfinite(spr) else 0.0)
                        if reason != "expiry" else mid, spr, abs(q[j]) * uc, reason)
                       for i, j, e, t, k, sg, mid, spr, uc, reason in U.trades]
        self.ledger.sort(key=lambda x: x[0])
        self.hedge_pass()
        res = self.result()
        res.meta["engine"] = "fast"
        return res


def unit_aggregates(strategy: Strategy, store: ChainStore, market: MarketData, start=None, end=None,
                    close_at_end: bool = True) -> UnitAgg:
    """Per-leg unit aggregates for the strategy's leg selectors and schedule (quantities ignored), cached on the store."""
    cache = store.__dict__.setdefault("_unit_cache", {})
    k = _key(strategy, market, start, end, close_at_end)
    if k not in cache:
        cache[k] = _Static(strategy, store, market, start, end, close_at_end).build()
    return cache[k]


def run_static(strategy: Strategy, store: ChainStore, market: MarketData, start=None, end=None,
               close_at_end: bool = True):
    if not strategy.is_static():
        raise ValueError("run_static needs a static strategy (see Strategy.is_static)")
    U = unit_aggregates(strategy, store, market, start, end, close_at_end)
    return _Static(strategy, store, market, start, end, close_at_end).combine(U)
