import numpy as np
import pandas as pd
import pytest

from optbt.engine.checks import check_run
from optbt.engine.loop import run
from optbt.research.studies.hmm_options import (lagged_signal, leg_rule, load_states, regime_schedule, static_mix,
                                                strategy)

EVENTS = """date,model,state,dur,end,complete
2015-03-02,hmm,1,6,2015-03-10,True
2015-03-10,hmm,0,2,2015-03-12,True
2015-03-12,hmm,1,78,2015-07-01,True
2015-07-01,hmm,0,14,2015-07-21,True
2015-07-21,hmm,1,40,2015-09-15,True
"""


@pytest.fixture
def events(tmp_path):
    p = tmp_path / "events.csv"
    p.write_text(EVENTS)
    return p


@pytest.fixture
def days(daily_store):
    return daily_store.calendar.normalize()


def test_load_states_maps_segments_to_days(events, days):
    st = load_states(events, days)
    assert st["2015-03-09"] == 1 and st["2015-03-10"] == 0 and st["2015-03-11"] == 0 and st["2015-03-12"] == 1
    assert st["2015-06-30"] == 1 and st["2015-07-01"] == 0 and pd.isna(st.get(pd.Timestamp("2015-02-27")))


def test_load_states_rejects_gaps_and_repeats(tmp_path, days):
    p = tmp_path / "bad.csv"
    p.write_text(EVENTS.replace("2015-03-12,hmm,1,78", "2015-03-13,hmm,1,77"))
    with pytest.raises(ValueError, match="contiguous"):
        load_states(p, days)
    p.write_text(EVENTS.replace("2015-03-10,hmm,0,2", "2015-03-10,hmm,1,2"))
    with pytest.raises(ValueError, match="alternat"):
        load_states(p, days)


def test_lagged_signal_uses_the_state_k_trading_days_earlier(events, days):
    st = load_states(events, days)
    s0, s2 = lagged_signal(st, days, 0), lagged_signal(st, days, 2)
    assert s0["2015-03-10"] == 0 and s2["2015-03-10"] == 1 and s2["2015-03-12"] == 0 and s2["2015-03-13"] == 0
    assert s2["2015-03-16"] == 1  # 2015-03-12 is two trading days before 2015-03-16
    assert s2.index.equals(days)


def test_schedule_rolls_a_week_before_expiry_and_on_flips(events, days, daily_store):
    sig = lagged_signal(load_states(events, days), days, 1)
    sched, rows = regime_schedule(sig, daily_store, end="2015-09-14")
    d = pd.to_datetime(list(sched.dates))
    e = pd.to_datetime(list(sched.expiries))
    assert d[0] == pd.Timestamp("2015-03-03") and d.is_monotonic_increasing and d.is_unique
    dte_open = (e - d).days
    assert ((dte_open >= 21) & (dte_open <= 52)).all() and float(np.median(np.abs(dte_open - 30))) <= 10
    prev = sig.shift()
    flips = set(sig.index[(sig != prev) & sig.notna() & prev.notna() & (sig.index <= "2015-09-14")])
    assert flips <= set(d)  # every regime change is a roll
    for j in range(1, len(d)):
        if d[j] not in flips:  # a same-regime roll happens at the first snapshot with <= 7 days left
            assert (e[j - 1] - d[j]).days <= 7
            before = days[days < d[j]][-1]
            assert (e[j - 1] - before).days > 7
    assert list(rows.loc[pd.to_datetime(sched.dates) + pd.Timedelta(15.5, "h"), "risk_on"]) == \
        [int(sig[x]) for x in d]


def test_schedule_is_causal(events, days, daily_store):
    st = load_states(events, days)
    flipped = st.copy()
    flipped.loc["2015-08-03":] = 1 - flipped.loc["2015-08-03":]
    a, _ = regime_schedule(lagged_signal(st, days, 1), daily_store, end="2015-09-14")
    b, _ = regime_schedule(lagged_signal(flipped, days, 1), daily_store, end="2015-09-14")
    cut = pd.Timestamp("2015-08-04")  # one trading day after the change
    ka = [(x, y) for x, y in zip(a.dates, a.expiries) if pd.Timestamp(x) < cut]
    kb = [(x, y) for x, y in zip(b.dates, b.expiries) if pd.Timestamp(x) < cut]
    assert ka == kb and a.dates != b.dates


def test_leg_rule_maps_regimes_to_calls_and_puts():
    f = leg_rule(0.35)
    on, off = f(pd.Series({"risk_on": 1})), f(pd.Series({"risk_on": 0}))
    assert len(on) == 1 and on[0].type == "C" and on[0].delta == pytest.approx(0.35) and on[0].qty == 1
    assert len(off) == 1 and off[0].type == "P" and off[0].delta == pytest.approx(-0.35) and off[0].qty == 1


def test_regime_run_holds_the_right_side(events, days, daily_store, legacy_market):
    sig = lagged_signal(load_states(events, days), days, 1)
    s = strategy(sig, daily_store, 0.35, end="2015-09-14")
    res = run(s, daily_store, legacy_market, end="2015-09-14")
    assert res.meta["engine"] == "loop" and check_run(res) == []
    opens = res.ledger[res.ledger.reason == "open"]
    side = sig.reindex(opens.ts.dt.normalize()).to_numpy()
    assert ((opens.type.to_numpy() == "C") == (side == 1)).all()
    assert (opens.qty == 1).all() and len(opens) == len(s.schedule.dates)
    assert not (res.ledger.reason == "expiry").any()  # always rolled before expiry
    held = res.extra["in_position"]
    assert held.loc["2015-03-04":"2015-09-11"].all()


def test_static_mix_weights_by_time_share():
    i = pd.date_range("2020-01-01", periods=4)
    c, p = pd.Series([1.0, 1, 1, 1], i), pd.Series([0.0, 0, 0, 0], i)
    sig = pd.Series([1, 1, 1, 0], i)
    mix, share = static_mix(c, p, sig)
    assert share == pytest.approx(0.75) and mix.tolist() == pytest.approx([0.75] * 4)


def test_v1_strategies_are_unchanged_by_the_sizing_option(events, days, daily_store):
    from optbt.research.studies.hmm_options import variants
    from optbt.spec.strategy import Contracts, Delta
    st = load_states(events, days)
    a, b = variants(st, daily_store), variants(st, daily_store, "delta")
    assert all(isinstance(v[3].sizing, Contracts) for v in a.values())
    assert all(isinstance(v[3].sizing, Delta) and v[3].sizing.frac == 1.0 for v in b.values())
    assert a["HMM_d35_t1"][3].config_hash() != b["HMM_d35_t1"][3].config_hash()


@pytest.fixture
def unit_run(events, days, daily_store, legacy_market):
    sig = lagged_signal(load_states(events, days), days, 1)
    return run(strategy(sig, daily_store, 0.35, end="2015-09-14"), daily_store, legacy_market, end="2015-09-14")


def test_dollar_account_reconciles_with_the_engine_when_not_compounding(unit_run):
    from optbt.research.studies.hmm_options import dollar_account
    zero = pd.Series(0.0, index=unit_run.daily.index.normalize().unique())
    acct, rolls = dollar_account(unit_run, zero, a0=100_000.0, compound=False)
    assert acct.iloc[-1] - 100_000.0 == pytest.approx(unit_run.daily.pnl.sum(), abs=1e-6)
    assert (rolls.units == 1.0).all()


def test_dollar_account_sizes_each_roll_to_current_equity(unit_run, legacy_market):
    from optbt.research.studies.hmm_options import dollar_account
    zero = pd.Series(0.0, index=unit_run.daily.index.normalize().unique())
    acct, rolls = dollar_account(unit_run, zero, a0=100_000.0)
    assert len(rolls) == (unit_run.ledger.reason == "open").sum()
    assert (rolls.units * rolls.unit_notional).to_numpy() == pytest.approx(rolls.equity.to_numpy(), rel=1e-12)
    assert rolls.equity.iloc[0] == pytest.approx(100_000.0)
    assert rolls.contracts.iloc[0] == pytest.approx(100_000.0 / unit_run.daily.notional.iloc[0], rel=1e-12)
    # equity carried from one roll to the next is the account value just before the new book's costs
    j = 3
    before = acct[acct.index < rolls.index[j].normalize()].iloc[-1]
    d = unit_run.daily.loc[rolls.index[j]]
    L = unit_run.ledger[(unit_run.ledger.ts == rolls.index[j])]
    close_cost = L[L.reason != "open"].cost.sum()
    assert rolls.equity.iloc[j] == pytest.approx(before + rolls.units.iloc[j - 1] * (d.opt_pnl - close_cost), rel=1e-12)
