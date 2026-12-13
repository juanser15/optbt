"""Monthly(day='opex'): roll at the clock snapshot of each standard monthly expiry day (third Friday; the previous
session when that Friday is a holiday, e.g. Good Friday 2014-04-18 -> Thursday 04-17)."""
import pandas as pd

from optbt.engine.loop import run
from optbt.spec.strategy import Contracts, Leg, Monthly, NearestMonthly, Strategy


def _s(start="2014-01-01", end="2014-12-31"):
    legs = (Leg("C", delta=0.40), Leg("P", delta=-0.40), Leg("C", delta=0.15, qty="gamma_neutral"),
            Leg("P", delta=-0.15, qty="gamma_neutral"))
    return Strategy("SPY", Monthly(day="opex"), legs, NearestMonthly(min_dte=28), Contracts(1))


def test_rolls_on_opex_days(daily_store, legacy_market):
    res = run(_s(), daily_store, legacy_market, start="2014-01-01", end="2014-12-31")
    rolls = pd.DatetimeIndex([t for t, k, _ in res.events.itertuples(index=False) if k == "roll"]).normalize()
    want = ["2014-01-17", "2014-02-21", "2014-03-21", "2014-04-17", "2014-05-16", "2014-06-20", "2014-07-18",
            "2014-08-15", "2014-09-19", "2014-10-17", "2014-11-21", "2014-12-19"]
    assert [str(d.date()) for d in rolls] == want


def test_opex_roll_settles_expiring_book_then_opens_next_monthly(daily_store, legacy_market):
    res = run(_s(), daily_store, legacy_market, start="2014-01-01", end="2014-12-31")
    L = res.ledger
    o = L[(L.reason == "open") & (L.ts.dt.date == pd.Timestamp("2014-04-17").date())]
    assert set(o.expiry.astype(str).str[:10]) == {"2014-05-17"}  # next monthly, 30 DTE (Saturday-dated then)
    day = L[L.ts.dt.date == pd.Timestamp("2014-04-17").date()]
    assert set(day[day.reason == "expiry"].expiry.astype(str).str[:10]) == {"2014-04-19"}  # held to expiry: intrinsic
    assert not (day.reason == "close").any()  # nothing left to close: no spread paid on the expiring legs
    assert res.qa["skipped_rolls"] == 0 and res.qa["expiry_settles"] >= 11
