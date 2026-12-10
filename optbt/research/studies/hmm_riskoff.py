"""HMM risk-off structures (study v5): 1x SPY in risk-on; in risk-off one of

  collar      1x SPY + long put -d + short call +d (one contract per 100 shares of equity)
  gn_collar   1x SPY + short call +d + long put -d, put quantity making the book's gamma 0 at entry
  backspread  T-bills + short 50-delta put + long -d puts, gamma 0 at entry (one short per 100 shares)
  small_put   T-bills + long put -d sized to -0.3x equity delta, only until the first expiry of each risk-off regime

against SPY buy & hold and the SPY-on / T-bills-off baseline. Regimes: spx-regime-history_1 (riskOff), t1. Accounts
are resized to equity at every roll; free cash earns T-bills (hmm_options.replay). Design:
docs/superpowers/specs/2026-12-10-hmm-riskoff-design.md."""
from __future__ import annotations

import numpy as np
import pandas as pd

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.research.bootstrap import block_bootstrap_diff
from optbt.research.studies.hmm_options import bh, lagged_signal, regime_schedule, replay
from optbt.research.studies.hmm_surface import LAG, TENORS, account_metrics, n_trades
from optbt.spec.strategy import Contracts, Delta, FromSchedule, Leg, Strategy

START, END = "2012-03-07", "2023-08-14"
STRUCTURES = ("collar", "gn_collar", "backspread", "small_put")
WINGS = (0.25, 0.35)
TENORS_V5 = ("front", "1m")
CRITERIA = {"cagr_minus_spy": [">", 0.0], "sharpe_minus_spy": [">", 0.0], "diff_vs_base": [">", 0.0],
            "p_vs_base": ["<", 0.10]}
RISK_ON_DUMMY = (Leg("C", delta=0.50),)  # the replay holds SPY in risk-on; this book is never used


def legs_for(structure: str, d: float) -> tuple:
    if structure == "collar":
        return (Leg("P", delta=-d, qty=1), Leg("C", delta=d, qty=-1))
    if structure == "gn_collar":
        return (Leg("C", delta=d, qty=-1), Leg("P", delta=-d, qty="gamma_neutral"))
    if structure == "backspread":
        return (Leg("P", delta=-0.50, qty=-1), Leg("P", delta=-d, qty="gamma_neutral"))
    if structure == "small_put":
        return (Leg("P", delta=-d, qty=1),)
    raise ValueError(f"unknown structure {structure!r}")


def _rule(off_legs: tuple):
    def rule(row):
        return RISK_ON_DUMMY if int(row["risk_on"]) == 1 else off_legs
    return rule


def build(states: pd.Series, store, structure: str, tenor: str, d: float, start=START, end=END) -> Strategy:
    target, roll_dte, min_dte = TENORS[tenor]
    days = pd.DatetimeIndex(store.calendar).normalize().unique()
    sig = lagged_signal(states, days, LAG)
    sched, rows = regime_schedule(sig, store, start, end, tenor=target, roll_dte=roll_dte, min_dte=min_dte)
    legs = legs_for(structure, d)
    sizing = Delta(0.3) if structure == "small_put" else Contracts(1)
    return Strategy("SPY", sched, legs, FromSchedule(), sizing, signals=rows, leg_rule=_rule(legs))


def plan(structure: str, rows: pd.DataFrame, open_ts: list) -> tuple[list, list]:
    """Instrument per roll: SPY in risk-on; the structure in risk-off ("tbills" = the baseline)."""
    on = [int(rows.loc[t, "risk_on"]) == 1 for t in open_ts]
    out = []
    for j, o in enumerate(on):
        if o:
            out.append("stock")
        elif structure in ("collar", "gn_collar"):
            out.append("opt+stock")
        elif structure == "backspread":
            out.append("opt")
        elif structure == "small_put":
            out.append("opt" if j == 0 or on[j - 1] else "cash")
        elif structure == "tbills":
            out.append("cash")
        else:
            raise ValueError(f"unknown structure {structure!r}")
    return out, [1] * len(on)


def cells(states, store) -> dict:
    out = {}
    for st in STRUCTURES:
        for tenor in TENORS_V5:
            for d in WINGS:
                out[f"{st}_{tenor}_d{int(round(d * 100))}"] = (
                    "prereg", f"1x SPY in risk-on, {st} ({tenor}, {int(round(d * 100))}-delta wing) in risk-off beats SPY "
                    f"buy & hold on CAGR and Sharpe and beats SPY-on/T-bills-off (annual return).", dict(CRITERIA),
                    build(states, store, st, tenor, d), st)
    return out


def _name(n: str, version: str) -> str:
    return f"{n}-{version}"


def preregister_v5(registry, store, market, states, version: str) -> list[dict]:
    return [registry.preregister(_name(n, version), s, hyp, crit, store, market, start=START, end=END)
            for n, (tag, hyp, crit, s, _) in cells(states, store).items()]


def run_v5(store, market, registry, states, version: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    C = cells(states, store)
    missing = [n for n in C if registry.pending(_name(n, version)) is None]
    if missing:
        raise KeyError(f"not preregistered for {version}: {missing[:3]}...; run preregister_v5 first")
    days = store.calendar.normalize().unique()
    spy, cash = benchmark(market, days)
    rows, accts, spym = [], {}, None
    for name, (tag, hyp, crit, s, st) in C.items():
        res = run(s, store, market, start=START, end=END)
        open_ts = list(res.ledger[res.ledger.reason == "open"].ts.drop_duplicates())
        acct, rl = replay(res, cash, market, *plan(st, s.signals, open_ts))
        base, _ = replay(res, cash, market, *plan("tbills", s.signals, open_ts))
        if spym is None:
            sp = spy.loc[acct.index].copy()
            sp.iloc[0] = 0.0
            accts["SPY"] = 100_000 * (1 + sp).cumprod()
            spym = account_metrics(accts["SPY"], cash)
        tenor = name.split("_")[-2]
        accts.setdefault(f"BASE_{tenor}", base)
        accts[name] = acct
        m = account_metrics(acct, cash)
        r, rb = acct.pct_change().fillna(0.0), base.pct_change().fillna(0.0)
        b = block_bootstrap_diff(r, rb, lambda x: x.mean() * 252, seed=seed)
        ex = r.drop(r.loc["2020-02-15":"2020-04-30"].index)
        yrs = (acct.index[-1] - acct.index[0]).days / 365.25
        out = dict(**m, trades=n_trades(rl), cagr_minus_spy=m["cagr"] - spym["cagr"],
                   sharpe_minus_spy=m["sharpe"] - spym["sharpe"], diff_vs_base=b["point"], base_lo=b["lo"],
                   base_hi=b["hi"], p_vs_base=b["p_le_0"], base_cagr=account_metrics(base, cash)["cagr"],
                   cagr_ex_covid=float((1 + ex).prod() ** (1 / (yrs - 0.2)) - 1),
                   ret_2020=float(acct.loc["2020-12-31":].iloc[0] / acct.loc[:"2019-12-31"].iloc[-1] - 1),
                   violations=len(check_run(res)), skipped_rolls=int(res.qa.get("skipped_rolls", 0)))
        passed = registry.complete(_name(name, version), res, out)["passed"]
        rows.append(dict(name=name, structure=st, passed=passed, **out))
    T = pd.DataFrame(rows)
    T["bh_q"] = bh(T.set_index("name").p_vs_base).reindex(T.name).to_numpy()
    T.attrs["spy"] = spym
    return T, pd.DataFrame(accts)
