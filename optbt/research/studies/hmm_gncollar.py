"""Gamma-neutral collar as in "The Gamma-Neutral Collar" (SciTech, v1): 1 long put (-d) + 1 short call whose strike is
chosen so its vendor gamma matches the put's at entry; 60-120 DTE, rolled at 30 DTE (paper: 21-45). Two uses:

  riskoff  1x SPY in risk-on; SPY + collar in risk-off (HMM t1). Baseline: SPY on / T-bills off.
  always   SPY + collar at all times (the paper's overlay). Baseline: SPY.

Optional skew filter (paper's decision rule): collar only when the trailing put-skew rank is 0.2-0.6, else the
baseline's position. Pass: beats SPY buy & hold on CAGR and Sharpe and the use's baseline (block bootstrap)."""
from __future__ import annotations

import pandas as pd

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.research.bootstrap import block_bootstrap_diff
from optbt.research.studies.hmm_options import bh, lagged_signal, regime_schedule, replay
from optbt.research.studies.hmm_surface import LAG, account_metrics, n_trades
from optbt.spec.strategy import Contracts, FromSchedule, Leg, Strategy

START, END = "2013-04-09", "2023-08-14"
TENORS_GN = {"2m": (61, 30, 45), "3m": (91, 30, 70)}
PUTS = (0.20, 0.25, 0.30)
SKEW_BAND = (0.2, 0.6)
CELLS = [(d, t, u, f) for d in PUTS for t in TENORS_GN for u in ("riskoff", "always") for f in ("none", "skew")]
CRITERIA = {"cagr_minus_spy": [">", 0.0], "sharpe_minus_spy": [">", 0.0], "diff_vs_base": [">", 0.0],
            "p_vs_base": ["<", 0.10]}
RISK_ON_DUMMY = (Leg("C", delta=0.50),)


def collar(d: float) -> tuple:
    return (Leg("P", delta=-d, qty=1), Leg("C", gamma_match=True, qty=-1))


def _rule(legs):
    def rule(row):
        return RISK_ON_DUMMY if int(row["risk_on"]) == 1 else legs
    return rule


def build(states: pd.Series, F: pd.DataFrame, store, d: float, tenor: str, use: str, filt: str = "skew", start=START,
          end=END) -> Strategy:
    """filt "none" marks every snapshot skew_ok, so the filter is part of the strategy's inputs (and its hash)."""
    target, roll_dte, min_dte = TENORS_GN[tenor]
    days = pd.DatetimeIndex(store.calendar).normalize().unique()
    sig = lagged_signal(states, days, LAG) if use == "riskoff" else pd.Series(1.0, index=days)
    sched, rows = regime_schedule(sig, store, start, end, tenor=target, roll_dte=roll_dte, min_dte=min_dte)
    rk = F["put_skew_rk"].reindex(rows.index)
    ok = ((rk >= SKEW_BAND[0]) & (rk <= SKEW_BAND[1])).fillna(False).astype(bool)
    rows = rows.assign(skew_ok=True if filt == "none" else ok)
    legs = collar(d)
    if use == "riskoff":
        return Strategy("SPY", sched, legs, FromSchedule(), Contracts(1), signals=rows, leg_rule=_rule(legs))
    return Strategy("SPY", sched, legs, FromSchedule(), Contracts(1), signals=rows)


def plan(use: str, filt: str, rows: pd.DataFrame, open_ts: list) -> list:
    out = []
    for t in open_ts:
        on, ok = int(rows.loc[t, "risk_on"]) == 1, bool(rows.loc[t, "skew_ok"])
        idle = "stock" if use == "always" else "cash"
        if use == "riskoff" and on:
            out.append("stock")
        elif filt == "base" or (filt == "skew" and not ok):
            out.append(idle)
        else:
            out.append("opt+stock")
    return out


def _name(d, t, u, f, version):
    return f"gnc_{u}_{t}_d{int(round(d * 100))}_{f}-{version}"


def preregister_v6(registry, store, market, states, F, version: str) -> list[dict]:
    out = []
    for d, t, u, f in CELLS:
        hyp = (f"Gamma-neutral collar (paper v1), {int(round(d * 100))}-delta put, {t}, {u}, skew filter {f}: beats SPY "
               f"buy & hold on CAGR and Sharpe and beats {'SPY on/T-bills off' if u == 'riskoff' else 'SPY'}.")
        out.append(registry.preregister(_name(d, t, u, f, version), build(states, F, store, d, t, u, f), hyp,
                                        dict(CRITERIA), store, market, start=START, end=END))
    return out


def run_v6(store, market, registry, states, F, version: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = store.calendar.normalize().unique()
    spy, cash = benchmark(market, days)
    rows, accts, spym = [], {}, None
    for d, t, u, f in CELLS:
        name = _name(d, t, u, f, version)
        if registry.pending(name) is None:
            raise KeyError(f"{name} not preregistered")
        s = build(states, F, store, d, t, u, f)
        res = run(s, store, market, start=START, end=END)
        open_ts = list(res.ledger[res.ledger.reason == "open"].ts.drop_duplicates())
        acct, rl = replay(res, cash, market, plan(u, f, s.signals, open_ts))
        base, _ = replay(res, cash, market, plan(u, "base", s.signals, open_ts))
        if spym is None:
            sp = spy.loc[acct.index].copy()
            sp.iloc[0] = 0.0
            accts["SPY"] = 100_000 * (1 + sp).cumprod()
            spym = account_metrics(accts["SPY"], cash)
        accts.setdefault(f"BASE_{u}_{t}", base)
        accts[name] = acct
        m = account_metrics(acct, cash)
        r, rb = acct.pct_change().fillna(0.0), base.pct_change().fillna(0.0)
        b = block_bootstrap_diff(r, rb, lambda x: x.mean() * 252, seed=seed)
        ex = r.drop(r.loc["2020-02-15":"2020-04-30"].index)
        yrs = (acct.index[-1] - acct.index[0]).days / 365.25
        op = res.ledger[res.ledger.reason == "open"]
        calls = op[op.type == "C"]
        sp_open = market.spot_series.reindex(calls.ts).to_numpy()
        out = dict(**m, trades=n_trades(rl), cagr_minus_spy=m["cagr"] - spym["cagr"],
                   sharpe_minus_spy=m["sharpe"] - spym["sharpe"], diff_vs_base=b["point"], base_lo=b["lo"],
                   base_hi=b["hi"], p_vs_base=b["p_le_0"], base_cagr=account_metrics(base, cash)["cagr"],
                   base_sharpe=account_metrics(base, cash)["sharpe"],
                   cagr_ex_covid=float((1 + ex).prod() ** (1 / (yrs - 0.2)) - 1),
                   ret_2020=float(acct.loc["2020-12-31":].iloc[0] / acct.loc[:"2019-12-31"].iloc[-1] - 1),
                   collar_share=float(pd.Series(rl.choice).eq("opt+stock").mean()),
                   call_otm_pct=float((calls.strike.to_numpy() / sp_open - 1).mean()) if len(calls) else float("nan"),
                   violations=len(check_run(res)), skipped_rolls=int(res.qa.get("skipped_rolls", 0)))
        passed = registry.complete(name, res, out)["passed"]
        rows.append(dict(name=name, put=d, tenor=t, use=u, filt=f, passed=passed, **out))
    T = pd.DataFrame(rows)
    T["bh_q"] = bh(T.set_index("name").p_vs_base).reindex(T.name).to_numpy()
    T.attrs["spy"] = spym
    return T, pd.DataFrame(accts)
