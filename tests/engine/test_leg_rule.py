import pandas as pd

from optbt.engine.loop import run
from optbt.spec.rules import DeltaTrigger, MinResetGap, NoResetBelowDTE
from optbt.spec.strategy import Contracts, FromSchedule, Leg, Strategy

PUT = (Leg("P", delta=-0.10),)
SPREAD = (Leg("P", delta=-0.25), Leg("P", delta=-0.05, qty=-1))


def test_leg_rule_picks_the_structure_per_roll(daily_store, legacy_market, rolls):
    def rule(row):  # alternate structures by month parity of the snapshot the row is stamped at
        return SPREAD if row is not None and row.name.month % 2 == 0 else PUT
    sig = pd.DataFrame({"x": 1.0}, index=daily_store.calendar)
    s = Strategy("SPY", rolls, PUT, FromSchedule(), Contracts(1), signals=sig, leg_rule=rule,
                 rules=(DeltaTrigger(max_target_abs=None), MinResetGap(7), NoResetBelowDTE(10)))
    assert not s.is_static()
    res = run(s, daily_store, legacy_market, end="2016-12-31")
    opens = res.ledger[res.ledger.reason == "open"]
    n_legs = opens.groupby("ts").size()
    assert set(n_legs[n_legs.index.month % 2 == 0]) == {2} and set(n_legs[n_legs.index.month % 2 == 1]) == {1}
    # a re-strike re-opens the roll's own structure
    for t in res.events[res.events.kind == "trigger"].ts:
        k = res.ledger[(res.ledger.ts == t) & (res.ledger.reason == "restrike_open")]
        last_open = opens[opens.ts < t].ts.max()
        assert len(k) == len(opens[opens.ts == last_open])
