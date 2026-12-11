"""The 2026-12-10 vol-surface signals study, rebuilt from specs on causal features.

All strategies buy SPY puts on the rolls.csv schedule (from 2013-03-08), spend a premium budget per roll
(0.1% of notional before the study's equal-budget scaling) and lock in gains with the study's delta trigger."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark, standard
from optbt.research.bootstrap import block_bootstrap_diff
from optbt.signals.ranks import tercile, trailing_rank
from optbt.spec.rules import DeltaTrigger, KeepIf, MinResetGap, NoResetBelowDTE, VolTrigger
from optbt.spec.strategy import Budget, Contracts, FromSchedule, Leg, NearestExpiry, Strategy, TenorRule

BASE = 0.001                       # premium per roll, fraction of notional
MULT = {0: 1.5, 1: 1.0, 2: 0.5}    # wing-cost tercile: cheap -> spend more
RANKED = ("wing_cost", "put_skew", "call_skew", "rel_skew", "term")
SG_RULES = (DeltaTrigger(add=0.25, max_target_abs=0.15), MinResetGap(7), NoResetBelowDTE(10))
P10 = (Leg("P", delta=-0.10),)
START = "2013-03-08"

HYPOTHESES = {
    "S_P10_delta": ("prereg", "Reference: 10-delta put, one contract, delta lock-in.", {}),
    "D0_P10_const_prem": ("prereg", "Reference: constant premium budget.", {}),
    "D1_size": ("prereg", "Spending more when the 10-delta wing is cheap vs realized vol beats D0.",
                {"ann_ret_diff_vs_D0": [">", 0.0], "bootstrap_p_le_0": ["<", 0.10]}),
    "D2_skew": ("prereg", "Picking the structure by put-skew tercile beats D0.",
                {"ann_ret_diff_vs_D0": [">", 0.0], "bootstrap_p_le_0": ["<", 0.10]}),
    "D2b_rel_skew": ("posthoc", "Relative skew (p10/atm3m) instead of skew in vol points (found after D2 failed).", {}),
    "D3_term": ("prereg", "Short tenor and keep-if-inverted by term structure, plus a vol lock-in, beats D0.",
                {"ann_ret_diff_vs_D0": [">", 0.0], "bootstrap_p_le_0": ["<", 0.10]}),
}


def with_ranks(F: pd.DataFrame) -> pd.DataFrame:
    F = F.copy()
    for k in RANKED:
        if k in F and k + "_rk" not in F:
            F[k + "_rk"] = trailing_rank(F[k])
    return F


def _t(row, col) -> int:
    return tercile(row[col] if (row is not None and col in row.index) else None)


def _skew_legs(col):
    def rule(row):
        ps = _t(row, col)
        legs = {2: (Leg("P", delta=-0.25), Leg("P", delta=-0.05, qty=-1)), 1: P10, 0: (Leg("P", delta=-0.05),)}[ps]
        return legs + ((Leg("C", delta=0.10),) if _t(row, "call_skew_rk") == 0 else ())
    return rule


def _tenor(row):
    t = row["term"] if (row is not None and np.isfinite(row["term"])) else 0.9
    return FromSchedule() if t < 0.90 else NearestExpiry(35)


def strategies(F: pd.DataFrame, rolls) -> dict:
    budget = Budget(lambda ts, row, n: BASE * n)
    return {
        "S_P10_delta": Strategy("SPY", rolls, P10, FromSchedule(), Contracts(1), rules=SG_RULES),
        "D0_P10_const_prem": Strategy("SPY", rolls, P10, FromSchedule(), budget, rules=SG_RULES, signals=F),
        "D1_size": Strategy("SPY", rolls, P10, FromSchedule(),
                            Budget(lambda ts, row, n: MULT[_t(row, "wing_cost_rk")] * BASE * n), rules=SG_RULES,
                            signals=F),
        "D2_skew": Strategy("SPY", rolls, P10, FromSchedule(), budget, rules=SG_RULES, signals=F,
                            leg_rule=_skew_legs("put_skew_rk")),
        "D2b_rel_skew": Strategy("SPY", rolls, P10, FromSchedule(), budget, rules=SG_RULES, signals=F,
                                 leg_rule=_skew_legs("rel_skew_rk")),
        "D3_term": Strategy("SPY", rolls, P10, TenorRule(_tenor), budget, signals=F,
                            rules=SG_RULES + (VolTrigger("term", 1.05, 2.0),
                                              KeepIf(lambda row: row is not None and row["term"] > 1.0, 40))),
    }


def _name(name: str, version: str) -> str:
    return f"{name}-{version}"


def preregister_study(registry, store, market, F: pd.DataFrame, rolls, version: str, **run_kw) -> list[dict]:
    """Write the study's preregistrations (run separately, before run_study, from a committed tree)."""
    S = strategies(with_ranks(F), rolls)
    return [registry.preregister(_name(n, version), S[n], hyp, crit, store, market, start=START, **run_kw)
            for n, (tag, hyp, crit) in HYPOTHESES.items() if tag == "prereg"]


def _run_all(S: dict, store, market, **run_kw) -> dict:
    """name -> (strategy, RunResult, daily overlay return summed per calendar day)."""
    out = {}
    for name, s in S.items():
        res = run(s, store, market, start=START, **run_kw)
        out[name] = (s, res, res.daily.ret.groupby(res.daily.index.normalize()).sum())
    return out


def daily_returns(store, market, F: pd.DataFrame, rolls, **run_kw) -> pd.DataFrame:
    """Every study strategy's daily overlay return (P&L / notional), one column each. No registry write."""
    S = strategies(with_ranks(F), rolls)
    return pd.DataFrame({n: r for n, (_, _, r) in _run_all(S, store, market, **run_kw).items()})


def run_study(store, market, registry, F: pd.DataFrame, rolls, version: str, legacy: dict | None = None,
              seed: int = 0, **run_kw) -> pd.DataFrame:
    """Runs every strategy; preregistered ones need a pending registration (preregister_study) and their pass/fail
    comes from the registry's evaluation of the preregistered criteria."""
    S = strategies(with_ranks(F), rolls)
    missing = [n for n, h in HYPOTHESES.items() if h[0] == "prereg" and registry.pending(_name(n, version)) is None]
    if missing:
        raise KeyError(f"not preregistered for {version}: {missing}; run preregister_study first")
    R, rows = {}, []
    days = store.calendar.normalize().unique()
    spy, cash = benchmark(market, days)
    for name, (s, res, r) in _run_all(S, store, market, **run_kw).items():
        m = standard(r, spy, cash, res.ledger, stock_costs=float(res.daily.stk_cost.sum()))
        R[name] = (s, res, r, m)
    base = R["D0_P10_const_prem"][2]
    for name, (s, res, r, m) in R.items():
        bs = block_bootstrap_diff(r, base, lambda x: x.mean() * 252, seed=seed) if name != "D0_P10_const_prem" else None
        tag = HYPOTHESES[name][0]
        out = dict(m, sum_ret=float(r.sum()), resets=int((res.events.kind == "trigger").sum()),
                   ann_ret_diff_vs_D0=bs["point"] if bs else 0.0, ci_lo=bs["lo"] if bs else np.nan,
                   ci_hi=bs["hi"] if bs else np.nan, bootstrap_p_le_0=bs["p_le_0"] if bs else np.nan)
        if tag == "prereg":
            passed = registry.complete(_name(name, version), res, out)["passed"]
        else:
            registry.posthoc(_name(name, version), res, out, note=HYPOTHESES[name][1])
            passed = None
        rows.append(dict(name=name, tag=tag, passed=passed, violations=len(check_run(res)),
                         legacy_sum_ret=(legacy or {}).get(name, np.nan), **out))
    return pd.DataFrame(rows)
