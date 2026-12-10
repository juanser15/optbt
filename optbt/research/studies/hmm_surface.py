"""HMM regime study v3: tenors x deltas, options vs the same exposure in SPY, and a vol-surface switch.

Regimes come from the SPX regime history workbook (riskOff column, filtered and point-in-time; 1 = risk-on). The
book follows the state of the previous session (t1: what the workbook's own equity curve does, one close later).
Every book is sized at each roll to the account's equity in dollar delta (Delta(1.0)) and replayed in dollars with
the rest of the money in T-bills (hmm_options.replay):

  options          long call in risk-on, long put in risk-off
  delta_one_short  the same exposure in SPY: long in risk-on, short in risk-off
  delta_one_cash   long SPY in risk-on, T-bills in risk-off
  switch_short     options when they are cheap, SPY (long or short) when they are rich
  switch_cash      as switch_short, but T-bills instead of short SPY when puts are rich

Rich = the average of the trailing (2-year, causal) ranks of IV - RV (30-day ATM IV minus 21-day realized) and of
the skew on the side being bought (call skew for calls, put skew for puts) is at least 0.5; unknown -> cheap.
Preregistered test per (tenor, delta): switch_short beats the static mix of options and delta_one_short with the same
share of days in options (annual return, block bootstrap); Benjamini-Hochberg over the 25 cells."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark
from optbt.research.bootstrap import block_bootstrap_diff
from optbt.research.studies.hmm_options import bh, lagged_signal, leg_rule, regime_schedule, replay
from optbt.signals.ranks import trailing_rank
from optbt.spec.strategy import Delta, FromSchedule, Leg, Strategy

START, END = "2013-04-09", "2023-08-14"   # first snapshot with all richness ranks; end of the options store
LAG = 1
DELTAS = (0.20, 0.35, 0.50, 0.65, 0.80)
TENORS = {"front": (14, 3, 8), "1m": (30, 7, 21), "2m": (61, 21, 45), "3m": (91, 30, 70), "4m": (115, 40, 95)}
CRITERIA = {"switch_diff_vs_mix": [">", 0.0], "switch_p": ["<", 0.10]}
PLANS = ("options", "delta_one_short", "delta_one_cash", "switch_short", "switch_cash")


def inputs_path() -> Path:
    return Path(__file__).resolve().parents[3] / "registry" / "inputs" / "spx-regime-history_1-v1.xlsx"


def load_regimes(path, days: pd.DatetimeIndex) -> pd.Series:
    """1 = risk-on, 0 = risk-off on `days` (normalized); days the workbook lacks are NaN."""
    x = pd.read_excel(path)
    if "date" not in x or "riskOff" not in x:
        raise ValueError(f"{path}: needs date and riskOff columns, has {list(x.columns)}")
    d = pd.to_datetime(x["date"]).dt.normalize()
    if d.duplicated().any():
        raise ValueError(f"{path}: duplicate dates, e.g. {d[d.duplicated()].iloc[0].date()}")
    ro = x["riskOff"]
    if not ro.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        raise ValueError(f"{path}: riskOff must be boolean")
    st = pd.Series(1.0 - ro.astype(float).to_numpy(), index=d)
    days = pd.DatetimeIndex(days).normalize()
    return st.reindex(days).rename("risk_on")


def richness(F: pd.DataFrame, n: int = 504, min_n: int = 252) -> pd.DataFrame:
    """Per snapshot: vrp_rk, call/put scores and rich flags (score >= 0.5; unknown -> False)."""
    vrp_rk = trailing_rank(F["atm1m"] - F["rv21"], n=n, min_n=min_n)
    call = (vrp_rk + F["call_skew_rk"]) / 2
    put = (vrp_rk + F["put_skew_rk"]) / 2
    return pd.DataFrame({"vrp_rk": vrp_rk, "call_score": call, "put_score": put,
                         "rich_call": (call >= 0.5).fillna(False).astype(bool),
                         "rich_put": (put >= 0.5).fillna(False).astype(bool)}, index=F.index)


def build(states: pd.Series, R: pd.DataFrame, store, tenor: str, delta: float, start=START,
          end=END) -> tuple[Strategy, Strategy]:
    """(HMM call/put book, always-call book) on the tenor's roll rule, both delta-matched at each roll."""
    target, roll_dte, min_dte = TENORS[tenor]
    days = pd.DatetimeIndex(store.calendar).normalize().unique()
    sig = lagged_signal(states, days, LAG)
    sched, rows = regime_schedule(sig, store, start, end, tenor=target, roll_dte=roll_dte, min_dte=min_dte)
    flags = R[["rich_call", "rich_put"]].reindex(rows.index).fillna(False).astype(bool)
    rows = rows.join(flags)
    hmm = Strategy("SPY", sched, (Leg("C", delta=delta),), FromSchedule(), Delta(1.0), signals=rows,
                   leg_rule=leg_rule(delta))
    csched, _ = regime_schedule(pd.Series(1.0, index=days), store, start, end, tenor=target, roll_dte=roll_dte,
                                min_dte=min_dte)
    call = Strategy("SPY", csched, (Leg("C", delta=delta),), FromSchedule(), Delta(1.0))
    return hmm, call


def plans(rows: pd.DataFrame, open_ts: list) -> dict[str, tuple[list, list]]:
    """Instrument per roll for each account (see module doc)."""
    on = [int(rows.loc[t, "risk_on"]) == 1 for t in open_ts]
    rich = [bool(rows.loc[t, "rich_call"]) if o else bool(rows.loc[t, "rich_put"]) for t, o in zip(open_ts, on)]
    side = [1 if o else -1 for o in on]
    return {
        "options": (["opt"] * len(on), side),
        "delta_one_short": (["stock"] * len(on), side),
        "delta_one_cash": (["stock" if o else "cash" for o in on], side),
        "switch_short": (["stock" if r else "opt" for r in rich], side),
        "switch_cash": (["opt" if not r else ("stock" if o else "cash") for o, r in zip(on, rich)], side),
    }


def account_metrics(acct: pd.Series, cash: pd.Series) -> dict:
    r = acct.pct_change().fillna(0.0)
    ex = r - cash.reindex(acct.index).fillna(0.0)
    yrs = (acct.index[-1] - acct.index[0]).days / 365.25
    return dict(final=float(acct.iloc[-1]), cagr=float((acct.iloc[-1] / acct.iloc[0]) ** (1 / yrs) - 1),
                vol=float(r.std() * np.sqrt(252)), sharpe=float(ex.mean() / r.std() * np.sqrt(252)),
                max_dd=float((acct / acct.cummax() - 1).min()))


def n_trades(rolls: pd.DataFrame) -> int:
    """Option opens + closes in option segments, and stock trades (resizes, side changes, the final close)."""
    opt = int((rolls.choice == "opt").sum())
    sh = rolls.shares.to_numpy()
    stock = int((np.abs(np.diff(np.r_[0.0, sh])) > 1e-9).sum()) + int(abs(sh[-1]) > 1e-9)
    return 2 * opt + stock


def _held_share(rolls: pd.DataFrame, index: pd.DatetimeIndex) -> float:
    c = pd.Series(rolls.choice.to_numpy(), index=rolls.index.normalize()).reindex(index).ffill()
    return float((c == "opt").mean())


def cells(states: pd.Series, R: pd.DataFrame, store) -> dict:
    """name -> (tag, hypothesis, criteria, strategy)."""
    out = {}
    for tenor in TENORS:
        for d in DELTAS:
            dd = int(round(d * 100))
            hmm, call = build(states, R, store, tenor, d)
            out[f"HMM_{tenor}_d{dd}"] = (
                "prereg", f"{tenor} {dd}-delta, delta-matched, T-bills on free cash: buying the options when they are "
                f"cheap and the same exposure in SPY (long/short) when they are rich beats the static mix of the two "
                f"with the same share of days in options (annual return).", dict(CRITERIA), hmm)
            out[f"CALL_{tenor}_d{dd}"] = ("prereg", f"Reference: always long the {tenor} {dd}-delta call, "
                                          f"delta-matched.", {}, call)
    return out


def _name(n: str, version: str) -> str:
    return f"{n}-{version}"


def preregister_v3(registry, store, market, states, R, version: str) -> list[dict]:
    return [registry.preregister(_name(n, version), s, hyp, crit, store, market, start=START, end=END)
            for n, (tag, hyp, crit, s) in cells(states, R, store).items()]


def run_v3(store, market, registry, states, R, version: str, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs every cell, replays the accounts, completes the registrations. Returns (summary, daily accounts)."""
    C = cells(states, R, store)
    missing = [n for n in C if registry.pending(_name(n, version)) is None]
    if missing:
        raise KeyError(f"not preregistered for {version}: {missing[:3]}...; run preregister_v3 first")
    days = store.calendar.normalize().unique()
    _, cash = benchmark(market, days)
    rows, accts = [], {}
    for name, (tag, hyp, crit, s) in C.items():
        res = run(s, store, market, start=START, end=END)
        open_ts = list(res.ledger[res.ledger.reason == "open"].ts.drop_duplicates())
        out = dict(n_rolls=len(open_ts), violations=len(check_run(res)), skipped_rolls=int(res.qa.get("skipped_rolls", 0)))
        if name.startswith("CALL"):
            acct, rl = replay(res, cash, market)
            accts[name] = acct
            out.update({f"opt_{k}": v for k, v in account_metrics(acct, cash).items()}, opt_trades=n_trades(rl))
            sacct, srl = replay(res, cash, market, choice=["stock"] * len(open_ts))
            accts[name.replace("CALL", "LONGSPY")] = sacct
            out.update({f"spy_{k}": v for k, v in account_metrics(sacct, cash).items()},
                       decay_vs_spy=out["opt_cagr"] - account_metrics(sacct, cash)["cagr"])
        else:
            P = plans(s.signals, open_ts)
            got = {}
            for pn, (ch, sd) in P.items():
                acct, rl = replay(res, cash, market, choice=ch, side=sd)
                got[pn] = (acct, rl)
                accts[f"{name}:{pn}"] = acct
                out.update({f"{pn}_{k}": v for k, v in account_metrics(acct, cash).items()}, **{f"{pn}_trades": n_trades(rl)})
            out["decay_vs_d1"] = out["options_cagr"] - out["delta_one_short_cagr"]
            ra = {pn: got[pn][0].pct_change().fillna(0.0) for pn in got}
            w = _held_share(got["switch_short"][1], ra["switch_short"].index)
            mix = w * ra["options"] + (1 - w) * ra["delta_one_short"]
            b = block_bootstrap_diff(ra["switch_short"], mix, lambda x: x.mean() * 252, seed=seed)
            out.update(switch_opt_share=w, switch_diff_vs_mix=b["point"], switch_ci_lo=b["lo"], switch_ci_hi=b["hi"],
                       switch_p=b["p_le_0"], rich_share_rolls=float(np.mean([c == "stock" for c in P["switch_short"][0]])))
        passed = registry.complete(_name(name, version), res, out)["passed"]
        rows.append(dict(name=name, tag=tag, passed=passed, **out))
    T = pd.DataFrame(rows)
    hm = T.name.str.startswith("HMM")
    T.loc[hm, "bh_q"] = bh(T.loc[hm].set_index("name").switch_p).reindex(T.loc[hm, "name"]).to_numpy()
    return T, pd.DataFrame(accts)
