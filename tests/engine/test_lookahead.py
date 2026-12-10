import pandas as pd
import pytest

from optbt.engine.checks import perturb_after, perturb_market_after
from optbt.engine.loop import run
from optbt.spec.rules import DeltaTrigger, MinResetGap, NoResetBelowDTE
from optbt.spec.strategy import Budget, Contracts, FromSchedule, Hedge, Leg, Strategy

T = "2020-02-14"
MULT = {0: 1.5, 1: 1.0, 2: 0.5}


def _same_until(a, b, t):
    t = pd.Timestamp(t) + pd.Timedelta(1, "D")
    assert a.daily[a.daily.index < t].equals(b.daily[b.daily.index < t])
    for f in ("ledger", "events"):
        x, y = getattr(a, f), getattr(b, f)
        pd.testing.assert_frame_equal(x[x.ts < t].reset_index(drop=True), y[y.ts < t].reset_index(drop=True))


def _diverge_after(a, b, t):
    t = pd.Timestamp(t) + pd.Timedelta(1, "D")
    assert not a.daily[a.daily.index >= t].equals(b.daily[b.daily.index >= t])


@pytest.mark.parametrize("hedge", ["none", "daily"])
def test_lookahead_P10_delta(hedge, daily_store, legacy_market, rolls):
    s = Strategy("SPY", rolls, (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1),
                 rules=(DeltaTrigger(max_target_abs=None), NoResetBelowDTE(10)), hedge=Hedge(mode=hedge))
    st2, mk2 = perturb_after(daily_store, T, seed=7), perturb_market_after(legacy_market, T, seed=7)
    a, b = run(s, daily_store, legacy_market), run(s, st2, mk2)
    _same_until(a, b, T)
    _diverge_after(a, b, T)


def test_lookahead_D1(daily_store, legacy_market, rolls, spyth_root):
    F = pd.read_parquet(spyth_root / "sg_features.parquet")
    terc = lambda x: 1 if x is None or not pd.notna(x) else (0 if x < 1 / 3 else (2 if x > 2 / 3 else 1))  # noqa: E731
    s = Strategy("SPY", rolls, (Leg("P", delta=-0.10),), FromSchedule(),
                 Budget(lambda ts, row, n: MULT[terc(row["wing_cost_rk"] if row is not None else None)] * 0.001 * n),
                 rules=(DeltaTrigger(), MinResetGap(7), NoResetBelowDTE(10)), signals=F)
    st2, mk2 = perturb_after(daily_store, T, seed=11), perturb_market_after(legacy_market, T, seed=11)
    F2 = F.copy()
    late = F2.index > pd.Timestamp(T)
    F2.loc[late] = F2.loc[late].sample(frac=1.0, random_state=3).values  # shuffle the future signal rows
    s2 = Strategy(s.underlying, s.schedule, s.legs, s.tenor, s.sizing, rules=s.rules, signals=F2)
    a, b = run(s, daily_store, legacy_market), run(s2, st2, mk2)
    _same_until(a, b, T)
    _diverge_after(a, b, T)


def test_perturbed_store_never_touches_the_disk_cache(daily_store):
    st2 = perturb_after(daily_store, T, seed=1)
    assert st2.cache_root is None and st2.cache_dir is None
    assert daily_store.cache_root is not None
