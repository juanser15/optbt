"""HMM regime study: long SPY calls in the risk-on state, long SPY puts in the risk-off state.

Signal: the SPX HMM state (1 = risk-on, 0 = risk-off) from the events table (one row per state segment, state known
at the close of each day, filtered/point-in-time). Opened t0..t3 trading days after the state day: at the 15:30
snapshot of day d the book follows the state of day d-k. t0 reads the state of the same day, which uses that day's
close, so it is a diagnostic and cannot be traded.

Book: one contract per 100 shares of notional (v1) or sized so the entry dollar delta equals the notional (v2, the
exposure of holding SPY), |delta| 0.30-0.40 at entry, the listed expiry nearest 30 calendar
days with at least 21 (the store lists monthlies and quarter-ends, so entries are 21-50 days out). While the state holds the option is rolled at the first snapshot with <= 7 days left into a new 1-month
option; a state change closes it and opens the other side the same snapshot.

Null: a static mix that holds share p of the call book and 1-p of the put book every day, p = the share of days the
signal is risk-on (the same average exposure without the timing)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.metrics.standard import benchmark, standard
from optbt.research.bootstrap import block_bootstrap_diff
from optbt.spec.strategy import Contracts, Costs, Delta, FromSchedule, Leg, RollDates, Strategy

START, END = "2012-03-07", "2023-08-14"      # options store coverage (daily clock), after a 3-day lag warm-up
DELTAS = (0.40, 0.35, 0.30)
LAGS = (0, 1, 2, 3)
TENOR, ROLL_DTE, MIN_OPEN_DTE = 30, 7, 21  # the store lists monthlies and quarter-ends only (no weeklies)
CRITERIA = {"ann_ret_diff_vs_mix": [">", 0.0], "bootstrap_p_le_0": ["<", 0.10]}
# v1: one contract per 100 shares of notional; v2: entry dollar delta = notional (same exposure as holding SPY)
SIZINGS = {"notional": Contracts(1), "delta": Delta(1.0)}


# ---- signal -----------------------------------------------------------------------------------------------------
def load_states(path, days: pd.DatetimeIndex) -> pd.Series:
    """Daily state on `days` (normalized trading days) from the events table: state applies on date <= d < end."""
    ev = pd.read_csv(path, parse_dates=["date", "end"]).sort_values("date").reset_index(drop=True)
    if not ev.state.isin([0, 1]).all():
        raise ValueError(f"states must be 0/1, got {sorted(ev.state.unique())}")
    gap = ev.end.iloc[:-1].to_numpy() != ev.date.iloc[1:].to_numpy()
    if gap.any():
        i = int(np.argmax(gap))
        raise ValueError(f"segments are not contiguous: {ev.date[i].date()}..{ev.end[i].date()} then "
                         f"{ev.date[i + 1].date()}")
    rep = ev.state.iloc[1:].to_numpy() == ev.state.iloc[:-1].to_numpy()
    if rep.any():
        raise ValueError(f"states must alternate; repeated state at {ev.date[int(np.argmax(rep)) + 1].date()}")
    days = pd.DatetimeIndex(days).normalize().unique()
    k = np.searchsorted(ev.date.to_numpy(), days.to_numpy(), "right") - 1
    ok = (k >= 0) & (days.to_numpy() < ev.end.iloc[-1].to_datetime64())
    out = np.full(len(days), np.nan)
    out[ok] = ev.state.to_numpy()[k[ok]]
    return pd.Series(out, index=days, name="state")


def lagged_signal(states: pd.Series, days: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Signal used at the snapshot of day d: the state of the trading day `lag` sessions earlier."""
    days = pd.DatetimeIndex(days).normalize().unique()
    return states.reindex(days).shift(lag).rename(f"risk_on_t{lag}")


def leg_rule(delta: float):
    def rule(row):
        return (Leg("C", delta=delta),) if int(row["risk_on"]) == 1 else (Leg("P", delta=-delta),)
    return rule


# ---- schedule -----------------------------------------------------------------------------------------------------
def _pick_expiry(store, ts, day: pd.Timestamp, tenor: int, roll_dte: int, min_dte: int) -> str | None:
    """Listed expiry nearest `tenor` days with at least min_dte days (ties to the later one); if none, the nearest
    with more than roll_dte days."""
    for floor in (min_dte, roll_dte + 1):
        best = None
        for e in store.expiries(ts):
            dte = (pd.Timestamp(e) - day).days
            if dte >= floor and (best is None or (abs(dte - tenor), -dte) < best[0]):
                best = ((abs(dte - tenor), -dte), e)
        if best is not None:
            return best[1]
    return None


def regime_schedule(sig: pd.Series, store, start=None, end=None, tenor: int = TENOR, roll_dte: int = ROLL_DTE,
                    min_dte: int = MIN_OPEN_DTE) -> tuple[RollDates, pd.DataFrame]:
    """Roll dates and expiries for a 0/1 signal, plus the timestamped signal rows (column risk_on) for every snapshot.
    A roll happens at the first snapshot, on every signal change, and at the first snapshot with <= roll_dte days
    left on the held expiry; each roll buys the listed expiry nearest `tenor` days with at least min_dte days."""
    cal = pd.DatetimeIndex(store.calendar)
    day_ts = pd.Series(cal, index=cal.normalize())
    day_ts = day_ts[~day_ts.index.duplicated(keep="last")]
    lo = pd.Timestamp(start) if start is not None else day_ts.index[0]
    hi = pd.Timestamp(end) if end is not None else day_ts.index[-1]
    s = sig.reindex(day_ts.index)
    s = s[(s.index >= lo) & (s.index <= hi)].dropna()
    dates, exps, cur, held = [], [], None, None
    for day, v in s.items():
        v = int(v)
        if held is None or v != cur or (held - day).days <= roll_dte:
            e = _pick_expiry(store, day_ts[day], day, tenor, roll_dte, min_dte)
            if e is None:
                continue
            dates.append(day.strftime("%Y-%m-%d"))
            exps.append(e)
            cur, held = v, pd.Timestamp(e)
    rows = pd.DataFrame({"risk_on": s.astype(int).to_numpy()}, index=pd.DatetimeIndex(day_ts[s.index].to_numpy()))
    return RollDates(tuple(dates), tuple(exps)), rows


# ---- strategies ---------------------------------------------------------------------------------------------------
def strategy(sig: pd.Series, store, delta: float, start=START, end=END, costs: Costs = Costs(),
             sizing=SIZINGS["notional"]) -> Strategy:
    """Regime book: call in risk-on, put in risk-off."""
    sched, rows = regime_schedule(sig, store, start, end)
    return Strategy("SPY", sched, (Leg("C", delta=delta),), FromSchedule(), sizing, costs=costs, signals=rows,
                    leg_rule=leg_rule(delta))


def fixed_strategy(store, delta: float, side: str, start=START, end=END, costs: Costs = Costs(),
                   sizing=SIZINGS["notional"]) -> Strategy:
    """Always-call or always-put book on the same 1-month / roll-a-week-before cycle."""
    days = pd.DatetimeIndex(store.calendar).normalize().unique()
    sched, _ = regime_schedule(pd.Series(1.0, index=days), store, start, end)
    leg = Leg("C", delta=delta) if side == "C" else Leg("P", delta=-delta)
    return Strategy("SPY", sched, (leg,), FromSchedule(), sizing, costs=costs)


def static_mix(r_call: pd.Series, r_put: pd.Series, sig: pd.Series) -> tuple[pd.Series, float]:
    """p x call book + (1-p) x put book every day, p = share of days the signal is risk-on."""
    share = float((sig.dropna() == 1).mean())
    return (share * r_call + (1 - share) * r_put).rename("mix"), share



def replay(res, cash: pd.Series, market=None, choice=None, side=None, a0: float = 100_000.0, compound: bool = True,
           costs: Costs = Costs()) -> tuple[pd.Series, pd.DataFrame]:
    """Replay a unit run as a dollar account that is resized to its equity at every roll.

    At roll j the account holds, until the next roll, one of: "opt" = the run's option book scaled to
    units = equity / unit notional (the unit book is what the strategy's sizing opens on 100 x spot, so Contracts(1)
    matches notional and Delta(1.0) matches dollar delta); "stock" = side_j x equity / spot shares of SPY (the
    delta-one twin, long or short); "opt+stock" = both (e.g. a collar on 1x SPY); "cash" = T-bills only.
    Free cash (equity - option value at mid - long stock value)
    earns the T-bill rate; short-sale proceeds earn nothing. Option costs come from the run's ledger (old book's
    closing costs on the old units, opening costs on the new); stock trades pay half the spot spread plus
    stock_per_share on the shares traded. Dividends: longs receive, shorts pay, on the ex-date snapshot. A call the
    run exercises early (before an ex-date) delivers its shares, which are held until the next roll.
    compound=False keeps units = 1 (the engine's own P&L, for reconciliation).
    Returns (daily equity by day, one row per roll)."""
    d, L = res.daily, res.ledger
    opens = L[L.reason == "open"]
    open_ts = list(opens.ts.drop_duplicates())
    choice = ["opt"] * len(open_ts) if choice is None else list(choice)
    side = [1] * len(open_ts) if side is None else list(side)
    if len(choice) != len(open_ts) or len(side) != len(open_ts):
        raise ValueError(f"choice/side need one entry per roll ({len(open_ts)}), got {len(choice)}/{len(side)}")
    if market is None and any(c in ("stock", "opt+stock") for c in choice):
        raise ValueError("stock segments need market (spot, spread, dividends)")
    open_cost = opens.groupby("ts").cost.sum()
    other_cost = L[L.reason != "open"].groupby("ts").cost.sum()
    qty_open = opens.groupby("ts").qty.sum()
    ex_qty = L[L.reason == "exercise"].groupby("ts").qty.sum()  # early-exercised calls (closing qty)
    days = d.index.normalize()
    rf = cash.reindex(days).fillna(0.0).to_numpy()
    if market is not None:
        S = market.spot_series.reindex(d.index).ffill().to_numpy()
        half = (market.spot_spread_series.reindex(d.index).ffill().to_numpy() / 2.0 if costs.stock_half_spread
                else np.zeros(len(d)))
        div = market.dividends.groupby(market.dividends.index.normalize()).sum().reindex(days).fillna(0.0).to_numpy()
    else:
        S = half = div = np.zeros(len(d))
    roll_of = {t: j for j, t in enumerate(open_ts)}
    A, k, n, eq, rolls = float(a0), 0.0, 0.0, np.empty(len(d)), []
    vu_prev, s_prev = 0.0, np.nan
    for t, (ts, row) in enumerate(d.iterrows()):
        free = A - k * vu_prev - max(n, 0.0) * (s_prev if np.isfinite(s_prev) else 0.0)
        A += rf[t] * free + k * (row.opt_pnl - other_cost.get(ts, 0.0) + row.stk_pnl - row.stk_cost)
        if n != 0.0:
            A += n * (S[t] - s_prev + div[t])
        if k != 0.0 and ts in ex_qty.index:
            n += k * float(-ex_qty[ts]) * 100.0  # exercise delivers the shares; they are held until the next roll
        j = roll_of.get(ts)
        if j is not None:
            c = choice[j]
            if c not in ("opt", "stock", "cash", "opt+stock"):
                raise ValueError(f"choice must be opt/stock/cash/opt+stock, got {c!r}")
            k_new = (A / row.notional if compound else 1.0) if c in ("opt", "opt+stock") else 0.0
            n_new = side[j] * (A / S[t] if compound else row.notional / S[t]) if c in ("stock", "opt+stock") else 0.0
            stock_cost = abs(n_new - n) * (half[t] + costs.stock_per_share)
            rolls.append(dict(ts=ts, choice=c, side=int(side[j]), equity=A, unit_notional=float(row.notional),
                              units=k_new, contracts=k_new * float(qty_open[ts]), shares=n_new, spot=float(S[t])))
            A -= k_new * open_cost[ts] + stock_cost
            k, n = k_new, n_new
        if t == len(d) - 1 and n != 0.0:  # the run closes the options at the end; close the stock too
            A -= abs(n) * (half[t] + costs.stock_per_share)
            n = 0.0
        eq[t] = A
        vu_prev, s_prev = float(row.opt_value), S[t]
    acct = pd.Series(eq, index=d.index).groupby(days).last()
    return acct, pd.DataFrame(rolls).set_index("ts")


def dollar_account(res, cash: pd.Series, a0: float = 100_000.0, compound: bool = True) -> tuple[pd.Series, pd.DataFrame]:
    """The option book alone, resized to equity at every roll (see replay)."""
    return replay(res, cash, a0=a0, compound=compound)

def variants(states: pd.Series, store, sizing: str = "notional") -> dict[str, tuple[str, str, dict, Strategy, pd.Series | None]]:
    """name -> (tag, hypothesis, criteria, strategy, signal). sizing: "notional" (v1) or "delta" (v2)."""
    days = pd.DatetimeIndex(store.calendar).normalize().unique()
    sz = SIZINGS[sizing]
    note = "" if sizing == "notional" else " Sized to the dollar delta of the notional at entry (same exposure as SPY)."
    out = {}
    for d in DELTAS:
        dd = int(round(d * 100))
        out[f"CALL_d{dd}"] = ("prereg", f"Reference: always long the {dd}-delta 1-month call.{note}", {},
                              fixed_strategy(store, d, "C", sizing=sz), None)
        out[f"PUT_d{dd}"] = ("prereg", f"Reference: always long the {dd}-delta 1-month put.{note}", {},
                             fixed_strategy(store, d, "P", sizing=sz), None)
        for k in LAGS:
            sig = lagged_signal(states, days, k)
            if k == 0:
                out[f"HMM_d{dd}_t0"] = ("prereg", f"Diagnostic (not tradable: uses the state day's close at 15:30): "
                                        f"{dd}-delta call in risk-on / put in risk-off, opened the state day.{note}", {},
                                        strategy(sig, store, d, sizing=sz), sig)
            else:
                out[f"HMM_d{dd}_t{k}"] = ("prereg", f"{dd}-delta call in risk-on / put in risk-off, opened {k} trading "
                                          f"day(s) after the state day, beats the static call/put mix with the same "
                                          f"average exposure (annual return).{note}", dict(CRITERIA),
                                          strategy(sig, store, d, sizing=sz), sig)
    return out


def _name(name: str, version: str) -> str:
    return f"{name}-{version}"


def preregister_hmm(registry, store, market, states: pd.Series, version: str, sizing: str = "notional") -> list[dict]:
    return [registry.preregister(_name(n, version), s, hyp, crit, store, market, start=START, end=END)
            for n, (tag, hyp, crit, s, _) in variants(states, store, sizing).items()]


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (q) for one family."""
    p = p.dropna().sort_values()
    m = len(p)
    q = (p * m / np.arange(1, m + 1))[::-1].cummin()[::-1].clip(upper=1.0)
    return q.reindex(p.index)


def run_hmm(store, market, registry, states: pd.Series, version: str, seed: int = 0,
            sizing: str = "notional") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs every variant; preregistered ones complete their registration. Returns (summary, daily overlay returns)."""
    V = variants(states, store, sizing)
    missing = [n for n in V if registry.pending(_name(n, version)) is None]
    if missing:
        raise KeyError(f"not preregistered for {version}: {missing}; run preregister_hmm first")
    days = store.calendar.normalize().unique()
    spy, cash = benchmark(market, days)
    R, res_by = {}, {}
    for name, (_, _, _, s, _) in V.items():
        res = run(s, store, market, start=START, end=END)
        res_by[name] = res
        R[name] = res.daily.ret.groupby(res.daily.index.normalize()).sum()
    rows = []
    for name, (tag, hyp, crit, s, sig) in V.items():
        res, r = res_by[name], R[name]
        m = standard(r, spy, cash, res.ledger, stock_costs=float(res.daily.stk_cost.sum()))
        out = dict(m, sum_ret=float(r.sum()), n_rolls=len(s.schedule.dates))
        if sig is not None:
            dd = name.split("_")[1]
            mix, share = static_mix(R[f"CALL_{dd}"], R[f"PUT_{dd}"], sig.reindex(r.index))
            a = block_bootstrap_diff(r, mix, lambda x: x.mean() * 252, seed=seed)
            sh = block_bootstrap_diff(r, mix, lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0.0,
                                      seed=seed)
            out.update(risk_on_share=share, ann_ret_diff_vs_mix=a["point"], ci_lo=a["lo"], ci_hi=a["hi"],
                       bootstrap_p_le_0=a["p_le_0"], sharpe_diff_vs_mix=sh["point"], sharpe_ci_lo=sh["lo"],
                       sharpe_ci_hi=sh["hi"])
            R[f"MIX_{dd}_t{name[-1]}"] = mix
        passed = registry.complete(_name(name, version), res, out)["passed"]
        rows.append(dict(name=name, tag=tag, passed=passed, violations=len(check_run(res)),
                         skipped_rolls=int(res.qa.get("skipped_rolls", 0)), **out))
    T = pd.DataFrame(rows)
    ex = T.name.str.match(r"HMM_d\d+_t[123]$")
    T.loc[ex, "bh_q"] = bh(T.loc[ex].set_index("name").bootstrap_p_le_0).reindex(T.loc[ex, "name"]).to_numpy()
    return T, pd.DataFrame(R)


def events_path() -> Path:
    return Path(__file__).resolve().parents[3] / "registry" / "inputs" / "events_hmm-v1.csv"
