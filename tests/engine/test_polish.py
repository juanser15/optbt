"""Regression tests for the minor findings of the 2026-12-10 final review."""
import copy
import pickle

import numpy as np
import pandas as pd
import pytest

from optbt.data.market import gap_windows
from optbt.engine.checks import check_run
from optbt.engine.fastpath import run_static
from optbt.engine.loop import _Run, run
from optbt.spec.rules import DeltaTrigger, GainTrigger, NoResetBelowDTE
from optbt.spec.strategy import Contracts, FromSchedule, Hedge, Leg, RollDates, Strategy

P10 = (Leg("P", delta=-0.10),)
STR10 = (Leg("P", delta=-0.10), Leg("C", delta=0.10))


def _s(legs, sched, **kw):
    return Strategy("SPY", sched, legs, FromSchedule(), Contracts(1), **kw)


def _blank_slice(store, ts, expiry, type, keep_series=False):
    """copy of the store with every quote of one (snapshot, expiry, type) made one-sided (bid 0) for selection;
    keep_series=True keeps the already-cleaned marks (only the strike selection loses its quotes)"""
    s = copy.copy(store)
    sl = s._slice(ts, expiry, type)
    bid = s._bid.copy()
    bid[sl[0]:sl[1]] = 0.0
    s._bid, s.cache_dir, s.cache_root = bid, None, None
    s._series = dict(store._series) if keep_series else {}
    s.__dict__.pop("_unit_cache", None)
    return s


def test_end_is_inclusive(daily_store, legacy_market):
    sched = RollDates(("2015-03-02",), ("2015-06-19",))
    res = run(_s(P10, sched), daily_store, legacy_market, end="2015-03-31")
    assert res.daily.index.max() == pd.Timestamp("2015-03-31 15:30")


def test_skipped_first_roll_has_no_nan_returns(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-20", "2015-07-17"))  # 06-20 not listed
    res = run(_s(P10, sched), daily_store, legacy_market)
    assert res.daily.index.min() == pd.Timestamp("2015-04-01 15:30")
    assert res.daily.ret.notna().all() and check_run(res) == []
    bad = copy.copy(res)
    bad.daily = res.daily.copy()
    bad.daily.iloc[3, bad.daily.columns.get_loc("ret")] = np.nan
    assert any("ret" in v for v in check_run(bad))


def test_holiday_roll_date_moves_to_next_snapshot(daily_store, legacy_market):
    sched = RollDates(("2015-04-03", "2015-05-01"), ("2015-06-19", "2015-07-17"))  # Good Friday: no session
    res = run(_s(P10, sched), daily_store, legacy_market)
    mv = res.events[res.events.kind == "roll_moved"]
    assert list(mv.ts) == [pd.Timestamp("2015-04-06 15:30")]
    assert res.ledger.ts.min() == pd.Timestamp("2015-04-06 15:30")


def test_skip_and_final_close_unwind_the_hedge(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-04-01", "2015-05-01"), ("2015-06-19", "2015-07-18", "2015-07-17"))
    res = run(_s(STR10, sched, hedge=Hedge(mode="daily")), daily_store, legacy_market, end="2015-05-29")
    h = res.extra["hedge_shares"]
    assert h[pd.Timestamp("2015-04-01 15:30")] == 0.0  # book closed by the skipped roll: hedge unwound
    assert h.iloc[-1] == 0.0 and res.daily.stk_cost.iloc[-1] > 0  # closed at the end: stock sold too
    fast = run_static(_s(STR10, sched, hedge=Hedge(mode="daily")), daily_store, legacy_market, end="2015-05-29")
    assert np.allclose(fast.daily.ret, res.daily.ret, atol=1e-12, rtol=0)


def test_settlement_falls_back_to_last_finite_spot(daily_store, legacy_market):
    sched = RollDates(("2015-01-02", "2015-02-02"), ("2015-01-17", "2015-04-17"))
    mk = copy.copy(legacy_market)
    sp = legacy_market.spot_series.copy()
    sp[pd.Timestamp("2015-01-16 15:30")] = np.nan
    mk.spot_series = sp
    res = run(_s(P10, sched), daily_store, mk, end="2015-03-31")
    led = res.ledger[res.ledger.reason == "expiry"].iloc[0]
    S = legacy_market.spot("2015-01-15 15:30")
    assert led.price == max(led.strike - S, 0.0) and res.daily.opt_pnl.notna().all()


def test_option_expiring_at_entry_is_not_opened(daily_store, legacy_market):
    sched = RollDates(("2015-01-16",), ("2015-01-17",))
    res = run(_s(P10, sched), daily_store, legacy_market, end="2015-01-30")
    assert res.qa["skipped_rolls"] == 1 and len(res.ledger) == 0


def test_no_trade_on_a_stale_quote(daily_store, legacy_market):
    # find a contract carried (stale) on some snapshot, then try to open it there by strike
    for key, (s0, e0) in list(daily_store._contract.items())[::50]:
        cs = daily_store.series(*key)
        k = np.flatnonzero(cs.stale_days > 0)
        if len(k) and cs.idx[k[0]] < len(daily_store.calendar) - 1:
            break
    ts = daily_store.calendar[cs.idx[k[0]]]
    sched = RollDates((str(ts.date()),), (key[0],))
    res = run(_s((Leg(key[1], strike=key[2]),), sched), daily_store, legacy_market, end=str(ts.date()))
    assert res.qa["skipped_rolls"] == 1 and len(res.ledger) == 0
    assert "stale" in res.events[res.events.kind == "skip_roll"].detail.iloc[0]


def test_ledger_flags_stale_exits(daily_store, legacy_market, rolls):
    res = run(_s(P10, rolls), daily_store, legacy_market)
    assert "stale" in res.ledger.columns and (res.ledger[res.ledger.reason == "open"].stale == 0).all()


def test_dividends_before_calendar_start_are_ignored(daily_store, legacy_market, rolls):
    r = _Run(_s(P10, rolls), daily_store, legacy_market, None, None)
    first_ex = legacy_market.dividends[legacy_market.dividends.index >= daily_store.calendar[0].normalize()].index[0]
    assert min(r.div_at) == daily_store.calendar.normalize().get_indexer([first_ex])[0] or min(r.div_at) > 0


def test_gap_windows_are_causal_per_gap():
    cal = pd.date_range("2023-01-02 15:30", periods=40, freq="B")
    miss = np.zeros(40, bool)
    miss[0:3] = True      # gap at the very start: nothing before it
    miss[20:25] = True    # second gap: window = chain snapshots within 7 days before it
    w = gap_windows(cal, miss, overlap_days=7)
    assert [list(g) for g, _ in w] == [[0, 1, 2], [20, 21, 22, 23, 24]]
    assert len(w[0][1]) == 0
    assert all(cal[j] < cal[20] and cal[j] >= cal[20] - pd.Timedelta(7, "D") for j in w[1][1])


def test_pick_skips_nan_deltas(daily_store):
    ts = pd.Timestamp("2015-03-02 15:30")
    k = daily_store.pick(ts, "2015-06-19", "P", -0.10)
    s = copy.copy(daily_store)
    sl = s._slice(ts, "2015-06-19", "P")
    d = s._delta.copy()
    pos = sl[0] + int(np.flatnonzero(s._strike[sl[0]:sl[1]] == k)[0])
    d[pos] = np.nan
    s._delta = d
    k2 = s.pick(ts, "2015-06-19", "P", -0.10)
    assert k2 is not None and np.isfinite(k2) and k2 != k
    assert daily_store.pick_moneyness(ts, "2015-06-19", "P", 0.9, np.nan) is None


def test_listed_expiry_without_eligible_quote_skips(daily_store, legacy_market):
    ts = pd.Timestamp("2015-04-01 15:30")
    st = _blank_slice(daily_store, ts, "2015-07-17", "P")
    sched = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-19", "2015-07-17"))
    res = run(_s(P10, sched), st, legacy_market, end="2015-05-29")
    assert list(res.events[res.events.kind == "skip_roll"].ts) == [ts]


def test_restrike_without_quote_is_skipped(daily_store, legacy_market, rolls):
    s = _s(P10, rolls, rules=(DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10)))
    base = run(s, daily_store, legacy_market, end="2020-06-30", start="2020-01-01")
    t = base.events[base.events.kind == "trigger"].ts.iloc[0]
    exp = base.ledger[base.ledger.ts == t].expiry.iloc[0]
    res = run(s, _blank_slice(daily_store, t, exp, "P", keep_series=True), legacy_market, end="2020-06-30",
              start="2020-01-01")
    sk = res.events[(res.events.kind == "restrike_skipped") & (res.events.ts == t)]
    assert len(sk) == 1 and "no two-sided quote" in sk.detail.iloc[0]


def test_run_qa_carries_market_qa(daily_store, legacy_market, rolls):
    res = run(_s(P10, rolls), daily_store, legacy_market)
    assert res.qa["market_spot_spread_crossed_ts"] >= 2 and "market_parity_spot_ts" in res.qa


def test_event_order_is_canonical(daily_store, legacy_market):
    sched = RollDates(("2013-01-02", "2013-04-01"), ("2013-04-20", "2013-07-20"))
    s = _s((Leg("C", delta=0.35, qty=-1),), sched)
    a, b = run(s, daily_store, legacy_market, engine="loop"), run_static(s, daily_store, legacy_market)
    pd.testing.assert_frame_equal(a.events.reset_index(drop=True), b.events.reset_index(drop=True))


# ---- per-day golden locks (sums telescope; per-day equality does not) ------------------------------------------
TS_LOCK = {"P10_hold": (P10, ()), "P10_delta": (P10, (DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10))),
           "STR10_gain": (STR10, (GainTrigger(4.0), NoResetBelowDTE(10))),
           "BX13_hold": ((Leg("P", delta=-0.35, qty=-1), Leg("P", delta=-0.10, qty=3)), ())}


@pytest.mark.parametrize("key", list(TS_LOCK))
def test_golden_per_day_ts(key, daily_store, legacy_market, rolls, spyth_root):
    legs, rules = TS_LOCK[key]
    o = pickle.load(open(spyth_root / "ts_results.pkl", "rb"))["RES"][tuple(key.split("_"))][0]
    res = run(_s(legs, rolls, rules=rules), daily_store, legacy_market)
    r = res.daily.ret.copy()
    r.index = r.index.normalize()
    assert r.index.as_unit("ns").equals(o.index.as_unit("ns"))
    assert np.allclose(r.values, o.ret.values, atol=1e-15, rtol=0)


def test_golden_per_day_sg_S_P10_delta(daily_store, legacy_market, rolls, spyth_root):
    from optbt.spec.rules import MinResetGap
    o = pickle.load(open(spyth_root / "sg_results.pkl", "rb"))["RES"]["S_P10_delta"][0]
    s = _s(P10, rolls, rules=(DeltaTrigger(max_target_abs=0.15), MinResetGap(7), NoResetBelowDTE(10)))
    r = run(s, daily_store, legacy_market, start="2013-03-08", close_at_end=False).daily.ret
    r.index = r.index.normalize()
    assert r.index.as_unit("ns").equals(o.index.as_unit("ns"))
    assert np.allclose(r.values, o.ret.values, atol=1e-15, rtol=0)


def test_delta_pick_falls_back_to_own_greeks(daily_store, legacy_market):
    # 2022-07-15 carries no vendor greeks: a 30-delta call is picked with own IV/delta from the mid quotes
    sched = RollDates(("2022-07-15", "2022-08-19"), ("2022-08-19", "2022-09-16"))
    res = run(_s((Leg("C", delta=0.30, qty=-1),), sched), daily_store, legacy_market, end="2022-08-12")
    assert res.qa["skipped_rolls"] == 0 and res.qa["own_delta_picks"] == 1
    k = res.ledger[res.ledger.reason == "open"].strike.iloc[0]
    k_prev = daily_store.pick(pd.Timestamp("2022-07-14 15:30"), "2022-08-19", "C", 0.30)
    assert abs(k - k_prev) <= 6  # same neighbourhood as the vendor-delta pick one day earlier
