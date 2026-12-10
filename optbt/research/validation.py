"""External check of the engine against CBOE strategy indexes (SPX-based) with SPY replicas.

Replicas roll on each standard monthly expiry's last snapshot into the next monthly, hold to expiry and settle at
intrinsic against that snapshot's spot. Overlay P&L is over notional (100 x spot at entry); stock-based indexes add
SPY total return, cash-secured ones add the 3M T-bill. Known differences: SPY vs SPX (dividends, $1 vs $5 strikes),
15:30 vs the index's 11:30-12:00 VWAP roll and opening settlement, American vs European options, and costs (the
indexes trade at quotes without commissions, so the replicas run at zero cost)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.data.store import is_monthly
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.spec.strategy import Contracts, Costs, FromSchedule, Leg, RollDates, Strategy

SPECS = {  # name: (legs, base)
    "PUT": ((Leg("P", moneyness=1.0, qty=-1),), "cash"),
    "BXM": ((Leg("C", moneyness=1.0, qty=-1),), "spy"),
    "BXMD": ((Leg("C", delta=0.30, qty=-1),), "spy"),
    "PPUT": ((Leg("P", moneyness=0.95, qty=1),), "spy"),
}
THRESHOLDS = {"PUT": 0.95, "BXM": 0.95, "BXMD": 0.90, "PPUT": 0.90}   # monthly-return correlation, at least
ANN_DIFF = 0.015                                                     # |annual return difference| at most
ZERO = Costs(spread_frac=0.0, per_contract=0.0, stock_per_share=0.0, stock_half_spread=False)


def monthly_expiry_rolls(store, start=None, end=None) -> RollDates:
    cal = store.calendar
    days = cal.normalize()
    listed = {e for i in range(0, len(cal), 5) for e in store.expiries(cal[i]) if is_monthly(e)}
    by_month = {}
    for e in sorted(listed):  # one standard expiry per month (Saturday-dated before 2015 wins over its Friday)
        by_month[e[:7]] = e
    exps = sorted(by_month.values())
    dates, nxt = [], []
    for e, e2 in zip(exps[:-1], exps[1:]):
        k = int(np.searchsorted(days.values, np.datetime64(pd.Timestamp(e)), "right")) - 1
        if k < 0 or (pd.Timestamp(e) - days[k]).days > 3:
            continue
        d = days[k]
        if (start and d < pd.Timestamp(start)) or (end and d > pd.Timestamp(end)):
            continue
        dates.append(str(d.date()))
        nxt.append(e2)
    return RollDates(tuple(dates), tuple(nxt))


def replicate(name: str, store, market, start=None, end=None):
    base = SPECS[name][1]
    s = Strategy("SPY", monthly_expiry_rolls(store, start, end), SPECS[name][0], FromSchedule(), Contracts(1), costs=ZERO)
    res = run(s, store, market)
    r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    spy, cash = benchmark(market, r.index)
    return r + (spy if base == "spy" else cash).reindex(r.index).fillna(0.0), res


def compare(replica: pd.Series, index_level: pd.Series) -> dict:
    ir = index_level.sort_index().pct_change().dropna()
    common = replica.index.intersection(ir.index)
    a, b = replica.reindex(common), ir.reindex(common)
    ma = (1 + a).groupby(common.to_period("M")).prod() - 1
    mb = (1 + b).groupby(common.to_period("M")).prod() - 1
    yrs = (common[-1] - common[0]).days / 365.25
    return dict(corr_daily=float(np.corrcoef(a, b)[0, 1]), corr_monthly=float(np.corrcoef(ma, mb)[0, 1]),
                ann_ret_replica=float((1 + a).prod() ** (1 / yrs) - 1), ann_ret_index=float((1 + b).prod() ** (1 / yrs) - 1),
                ann_ret_diff=float((1 + a).prod() ** (1 / yrs) - (1 + b).prod() ** (1 / yrs)),
                te_ann=float((a - b).std() * np.sqrt(252)), n_common=int(len(common)),
                n_only_replica=int(len(replica.index.difference(ir.index))),
                n_only_index=int(len(ir.index.difference(replica.index))))


def _strategy(name: str, store) -> Strategy:
    return Strategy("SPY", monthly_expiry_rolls(store), SPECS[name][0], FromSchedule(), Contracts(1), costs=ZERO)


def preregister_validation(registry, store, market, version: str) -> list[dict]:
    """Registry names are cboe_<INDEX>-<version>: a re-run after a code fix is a new registration, the old one stays."""
    return [registry.preregister(f"cboe_{name}-{version}", _strategy(name, store), market=market, store=store,
                                 hypothesis=f"SPY replica tracks the CBOE {name} index",
                                 criteria={"corr_monthly": [">=", corr_min], "abs_ann_ret_diff": ["<=", ANN_DIFF]})
            for name, corr_min in THRESHOLDS.items()]


def run_validation(store, market, registry, indexes: pd.DataFrame, version: str) -> pd.DataFrame:
    missing = [n for n in THRESHOLDS if registry.pending(f"cboe_{n}-{version}") is None]
    if missing:
        raise KeyError(f"not preregistered for {version}: {missing}; run preregister_validation first")
    rows = {}
    for name, corr_min in THRESHOLDS.items():
        r, res = replicate(name, store, market)
        c = compare(r, indexes[name].dropna())
        c["abs_ann_ret_diff"] = abs(c["ann_ret_diff"])
        passed = registry.complete(f"cboe_{name}-{version}", res, c)["passed"]
        rows[name] = dict(c, passed=passed, corr_min=corr_min)
    return pd.DataFrame(rows).T
