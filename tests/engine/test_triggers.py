import numpy as np
import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.spec.rules import DeltaTrigger, GainTrigger, KeepIf, MinResetGap, NoResetBelowDTE, VolTrigger
from optbt.spec.strategy import (Budget, Contracts, FromSchedule, Leg, NearestExpiry, NearestMonthly, Premium, RollDates, Strategy,
                                 TenorRule)

TS = {  # ts_engine structures (2026-12-10 structures study)
    "P10": (Leg("P", delta=-0.10),), "P05": (Leg("P", delta=-0.05),),
    "STR10": (Leg("P", delta=-0.10), Leg("C", delta=0.10)),
    "BX13": (Leg("P", delta=-0.35, qty=-1), Leg("P", delta=-0.10, qty=3)),
    "ZCV1": (Leg("P", delta=-0.35, qty=-1), Leg("C", delta=0.35, qty=-1), Leg("P", delta=-0.10, qty="zero_premium"),
             Leg("C", delta=0.10, qty="zero_premium")),
}
# ts_engine trigger semantics: no reset gap, every long put watched, never within 10 days of expiry
TS_RULES = {"delta": (DeltaTrigger(add=0.25, max_target_abs=None), NoResetBelowDTE(10)),
            "gain": (GainTrigger(mult=4.0), NoResetBelowDTE(10))}
# sg_engine (signals study) semantics
SG_RULES = (DeltaTrigger(add=0.25, max_target_abs=0.15), MinResetGap(7), NoResetBelowDTE(10))
MULT = {0: 1.5, 1: 1.0, 2: 0.5}


def terc(x):
    return 1 if (x is None or not np.isfinite(x)) else (0 if x < 1 / 3 else (2 if x > 2 / 3 else 1))


@pytest.mark.parametrize("key", ["P10_delta", "P05_delta", "STR10_delta", "BX13_delta", "ZCV1_delta",
                                 "P10_gain", "P05_gain", "STR10_gain"])
def test_golden_ts_triggers(key, golden, daily_store, legacy_market, rolls):
    name, trig = key.split("_")
    s = Strategy("SPY", rolls, TS[name], FromSchedule(), Contracts(1), rules=TS_RULES[trig])
    res = run(s, daily_store, legacy_market)
    assert abs(res.daily.ret.sum() - golden[f"ts_{key}_sum_ret"]) < 1e-9
    assert (res.events.kind == "trigger").sum() == golden[f"ts_{key}_resets"]


@pytest.fixture(scope="module")
def sg_signals(spyth_root):
    return pd.read_parquet(spyth_root / "sg_features.parquet")


@pytest.fixture(scope="module")
def sg_signals_at_snapshot(sg_signals, daily_store):
    """The signals study read each day's features at that day's 15:30 (13:15) snapshot. Stamping the rows with the
    snapshot time states that claim explicitly (note: rv21, hence wing_cost, used the same day's 16:00 close)."""
    F = sg_signals.copy()
    snap = pd.Series(daily_store.calendar, index=daily_store.calendar.normalize())
    F.index = pd.DatetimeIndex(snap.reindex(F.index).values)
    return F[F.index.notna()]


def _legacy_expiry_artifact(res, store) -> float:
    """sg_engine marked a book past its expiry at the last mid and paid an exit commission at the next roll; the
    engine settles at intrinsic (no trade). Return the legacy-minus-engine sum_ret this explains."""
    adj = 0.0
    for r in res.ledger[res.ledger.reason == "expiry"].itertuples():
        cs = store.series(r.expiry, r.type, r.strike)
        q = -r.qty
        adj += q * 100.0 * (cs.mid[-1] - r.price) / res.daily.notional[r.ts]
        nxt = res.ledger[(res.ledger.ts > r.ts) & (res.ledger.reason == "open")].ts.min()
        adj -= abs(q) * 0.65 / res.daily.notional[nxt]
    return adj


def _sg(golden, daily_store, legacy_market, rolls, strat, key):
    res = run(strat, daily_store, legacy_market, start="2013-03-08", close_at_end=False)
    adj = _legacy_expiry_artifact(res, daily_store)
    assert abs(res.daily.ret.sum() + adj - golden[f"sg_{key}_sum_ret"]) < 1e-9
    assert (res.events.kind == "trigger").sum() == golden[f"sg_{key}_resets"]
    return res


def test_golden_S_P10_delta(golden, daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, TS["P10"], FromSchedule(), Contracts(1), rules=SG_RULES)
    _sg(golden, daily_store, legacy_market, rolls, s, "S_P10_delta")


def test_golden_D1_size(golden, daily_store, legacy_market, rolls, sg_signals_at_snapshot):
    sg_signals = sg_signals_at_snapshot
    bud = Budget(lambda ts, row, notional: MULT[terc(row["wing_cost_rk"])] * 0.001 * notional)
    s = Strategy("SPY", rolls, TS["P10"], FromSchedule(), bud, rules=SG_RULES, signals=sg_signals)
    res = _sg(golden, daily_store, legacy_market, rolls, s, "D1_size")
    assert not np.allclose(res.ledger.qty.abs(), 1.0)  # budget sizing really scaled the trades


def test_golden_D3_term(golden, daily_store, legacy_market, rolls, sg_signals_at_snapshot):
    sg_signals = sg_signals_at_snapshot
    def tenor(row):
        t = row["term"] if row is not None else 0.9
        return FromSchedule() if t < 0.90 else NearestExpiry(35)  # the study took the nearest listed expiry
    rules = SG_RULES + (VolTrigger("term", above=1.05, min_gain_mult=2.0),
                        KeepIf(lambda row: row is not None and row["term"] > 1.0, min_dte=40))
    s = Strategy("SPY", rolls, TS["P10"], TenorRule(tenor), Budget(lambda ts, row, n: 0.001 * n), rules=rules,
                 signals=sg_signals)
    res = _sg(golden, daily_store, legacy_market, rolls, s, "D3_term")
    assert (res.events.kind == "keep").sum() > 0
    # rolls.csv has no Nov-2019 roll: the short-tenor book bought 2019-10-01 expires 2019-11-15 before the next roll
    assert list(res.events[res.events.kind == "expiry_settle"].ts) == [pd.Timestamp("2019-11-15 15:30")]


def test_premium_sizing_spends_frac_of_notional(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-19", "2015-07-17"))
    res = run(Strategy("SPY", sched, TS["P10"], FromSchedule(), Premium(0.002)), daily_store, legacy_market)
    op = res.ledger[res.ledger.reason == "open"].iloc[0]
    k = daily_store.series(op.expiry, op.type, op.strike)
    mid = k.mid[k.at(daily_store.ts_index(op.ts))]
    assert op.qty * mid * 100 == pytest.approx(0.002 * 100 * legacy_market.spot(op.ts), rel=1e-12)


def test_restrike_skipped_near_expiry(daily_store, legacy_market):
    # 2020-03: the 10-delta put blows through +0.25 delta; with no NoResetBelowDTE rule the trigger may fire inside
    # 10 days of expiry, where a re-strike is refused (restrike_skipped, no reset)
    sched = RollDates(("2020-02-03", "2020-04-01"), ("2020-03-20", "2020-06-19"))
    res = run(Strategy("SPY", sched, TS["P10"], FromSchedule(), Contracts(1),
                       rules=(DeltaTrigger(add=0.25, max_target_abs=None),)), daily_store, legacy_market)
    sk = res.events[res.events.kind == "restrike_skipped"]
    assert len(sk) >= 1
    assert all((pd.Timestamp("2020-03-20") - t.normalize()).days < 10 for t in sk.ts)
    trig = res.events[res.events.kind == "trigger"]
    assert all((pd.Timestamp("2020-03-20") - t.normalize()).days >= 10 for t in trig.ts)


def test_premium_sizing_on_a_credit_book(daily_store, legacy_market):
    sched = RollDates(("2015-03-02", "2015-04-01"), ("2015-06-19", "2015-07-17"))
    short = (Leg("P", delta=-0.10, qty=-1), Leg("C", delta=0.10, qty=-1))
    res = run(Strategy("SPY", sched, short, FromSchedule(), Premium(0.002)), daily_store, legacy_market)
    op = res.ledger[(res.ledger.reason == "open") & (res.ledger.ts == pd.Timestamp("2015-03-02 15:30"))]
    prem = sum(r.qty * daily_store.series(r.expiry, r.type, r.strike).mid[
        daily_store.series(r.expiry, r.type, r.strike).at(daily_store.ts_index(r.ts))] * 100 for r in op.itertuples())
    assert (op.qty < 0).all()
    assert prem == pytest.approx(-0.002 * 100 * legacy_market.spot("2015-03-02 15:30"), rel=1e-12)


def test_premium_sizing_refuses_zero_premium_book(daily_store, legacy_market, rolls):
    with pytest.raises(ValueError, match="premium"):
        run(Strategy("SPY", rolls, TS["ZCV1"], FromSchedule(), Premium(0.001)), daily_store, legacy_market)


def test_restrike_keeps_zero_premium_with_sizing(daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, TS["ZCV1"], FromSchedule(), Contracts(2), rules=TS_RULES["delta"])
    res = run(s, daily_store, legacy_market)
    t = res.events[res.events.kind == "trigger"].ts.iloc[0]
    new = res.ledger[(res.ledger.ts == t) & (res.ledger.reason == "restrike_open")]
    i = daily_store.ts_index(t)
    net = sum(r.qty * daily_store.series(r.expiry, r.type, r.strike).mid[daily_store.series(r.expiry, r.type, r.strike).at(i)]
              for r in new.itertuples())
    assert abs(net) < 1e-9
    assert sorted(new.qty[new.qty < 0]) == [-2.0, -2.0]


def test_date_only_signals_are_used_from_the_next_day(daily_store, legacy_market, rolls, sg_signals):
    F = sg_signals.copy()  # date-stamped rows: assumed available only after that day's close
    seen = []

    def budget(ts, row, n):
        if row is None:  # first roll: no row dated before 2012-03-01
            assert ts.normalize() <= F.index[0]
        else:
            seen.append((ts, row.name))
        return 0.001 * n
    run(Strategy("SPY", rolls, TS["P10"], FromSchedule(), Budget(budget), signals=F), daily_store, legacy_market,
        end="2013-12-31")
    assert seen and all(name < ts.normalize() for ts, name in seen)
    assert all(F.index[F.index.get_loc(name) + 1] == ts.normalize() or name == F.index[F.index < ts.normalize()][-1]
               for ts, name in seen)
