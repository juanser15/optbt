"""0DTE support: minute clock read per day, Daily(time) schedule, settlement at the official close, P&L exits that
close and stay flat. Real fixture: SPY 2025-12-08 (0DTE) and 2025-12-19 expiries, 670-700 strikes, cbbo-1m."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data import pipeline as pl
from optbt.data import sources as src
from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import run
from optbt.spec.rules import ExitAt
from optbt.spec.strategy import Contracts, Daily, Hedge, Leg, NearestExpiry, Strategy

FX = Path(__file__).resolve().parents[1] / "fixtures"
DAY = pd.Timestamp("2025-12-08")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    r = tmp_path_factory.mktemp("zdte")
    chain = src.create("chain", {"source": "databento_parquet", "underlying": "SPY",
                                 "definition": str(FX / "databento_spy_20251208_0dte_definition.parquet"),
                                 "cbbo": str(FX / "databento_spy_20251208_0dte_cbbo1m.parquet")})
    spot = src.create("spot", {"source": "bars_file", "path": str(FX / "ext_spy_1min_20251208.csv"), "ts_col": "datetime"})
    rate = src.create("rate", {"source": "constant", "value": 0.0364})
    divs = src.create("dividends", {"source": "exdate_history", "path": str(FX / "ext_spy_div_hist.json")})
    pl.ingest(chain, spot, rate, divs, str(r), clocks=("1m", "all"), days=[DAY])
    mk = r / "market"
    mk.mkdir()
    bars = pd.read_csv(FX / "ext_spy_1min_20251208.csv", parse_dates=["datetime"]).set_index("datetime")
    close = float(bars.close.loc[DAY + pd.Timedelta("15h59min")])  # the 15:59 bar closes at 16:00
    pd.DataFrame({"irx": [3.64, 3.64]}, index=pd.to_datetime(["2025-12-05", DAY])).to_parquet(mk / "irx.parquet")
    pd.DataFrame({"div": [1.831]}, index=pd.to_datetime(["2025-09-19"])).to_parquet(mk / "spy_div.parquet")
    pd.DataFrame({"close": [683.0, close]}, index=pd.to_datetime(["2025-12-05", DAY])).to_parquet(mk / "spy_close.parquet")
    return r, close


def _store(root, clock):
    return ChainStore(str(root), clock=clock, cache_dir=str(root / f"cache_{clock}")), MarketData(str(root), clock=clock)


STRANGLE = (Leg("C", moneyness=1.005, qty=-1), Leg("P", moneyness=0.995, qty=-1))


def test_minute_clock_is_readable(root):
    r, _ = root
    st, mk = _store(r, "1m")
    cal = st.calendar
    assert cal[0] == DAY + pd.Timedelta("9h31min") and cal[-1] == DAY + pd.Timedelta("16h") and len(cal) == 390
    assert "2025-12-08" in st.expiries(DAY + pd.Timedelta("10h30min"))
    assert mk.calendar().equals(cal)


def test_daily_schedule_enters_at_time_and_settles_at_close(root):
    r, close = root
    st, mk = _store(r, "1m")
    s = Strategy("SPY", Daily("10:30"), STRANGLE, NearestExpiry(min_dte=0), Contracts(1), settle="close")
    res = run(s, st, mk)
    op = res.ledger[res.ledger.reason == "open"]
    assert set(op.ts) == {DAY + pd.Timedelta("10h30min")} and set(op.expiry) == {"2025-12-08"}
    ex = res.ledger[res.ledger.reason == "expiry"]
    assert len(ex) == 2
    for x in ex.itertuples():  # intrinsic at the official 16:00 close, not the last snapshot's spot
        intr = max(x.strike - close, 0.0) if x.type == "P" else max(close - x.strike, 0.0)
        assert x.price == pytest.approx(intr, abs=1e-12)
    ev = res.events
    assert ev[ev.kind == "expiry_settle"].detail.str.contains(f"S={close:.4f}").all()


def test_settle_close_differs_from_snapshot_on_hourly_clock(root):
    r, close = root
    st, mk = _store(r, "all")
    base = dict(underlying="SPY", schedule=Daily("10:30"), legs=STRANGLE, tenor=NearestExpiry(min_dte=0))
    a = run(Strategy(**base, settle="close"), st, mk).events
    b = run(Strategy(**base), st, mk).events
    sa = a[a.kind == "expiry_settle"].detail.iloc[0]
    sb = b[b.kind == "expiry_settle"].detail.iloc[0]
    assert f"S={close:.4f}" in sa and sa != sb  # default keeps the snapshot spot (15:30 on this clock)


def test_settle_default_keeps_config_hash():
    s = Strategy("SPY", Daily("10:30"), STRANGLE, NearestExpiry(min_dte=0))
    t = Strategy("SPY", Daily("10:30"), STRANGLE, NearestExpiry(min_dte=0), settle="snapshot")
    assert s.config_hash() == t.config_hash()


def test_exit_closes_and_stays_flat_until_next_entry(root):
    r, _ = root
    st, mk = _store(r, "1m")
    s = Strategy("SPY", Daily("10:30"), STRANGLE, NearestExpiry(min_dte=0), Contracts(1), settle="close",
                 rules=(ExitAt(take_profit=0.01, stop_loss=0.01),))
    res = run(s, st, mk)
    L = res.ledger
    cl = L[L.reason == "exit_close"]
    assert len(cl) == 2 and cl.ts.nunique() == 1
    t_exit = cl.ts.iloc[0]
    assert t_exit > DAY + pd.Timedelta("10h30min")
    assert not (L.reason == "expiry").any()  # flat: nothing left to settle
    after = res.daily[res.daily.index > t_exit]
    assert (after.opt_value == 0).all() and (after.opt_pnl == 0).all()
    assert (res.events.kind == "exit").sum() == 1


def test_exit_threshold_uses_entry_credit(root):
    r, _ = root
    st, mk = _store(r, "1m")
    s = Strategy("SPY", Daily("10:30"), STRANGLE, NearestExpiry(min_dte=0), Contracts(1), settle="close",
                 rules=(ExitAt(take_profit=0.3, stop_loss=0.3),))
    res = run(s, st, mk)
    d = res.daily
    credit = -d.opt_value.iloc[0]
    assert credit > 0  # short premium: a credit book
    cum = d.opt_pnl.cumsum()
    ex = res.ledger[res.ledger.reason == "exit_close"]
    inside = (cum < 0.3 * credit) & (cum > -0.3 * credit)
    if len(ex):
        t = ex.ts.iloc[0]
        assert not inside.loc[t] and inside.loc[:t].iloc[:-1].all()  # first minute the mark crosses the band
    else:
        assert inside.loc[:d.index[-2]].all()


def test_exit_closes_count_as_trades(root):
    from optbt.metrics.standard import TRADE_REASONS
    assert "exit_close" in TRADE_REASONS
