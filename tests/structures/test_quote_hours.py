"""QuoteHourSource on a small hand-made store: prices, morning settlement, dead quotes, half days, by-year spreads."""
import numpy as np
import pandas as pd
import pytest

from optbt.structures.engine import run_structure
from optbt.structures.sources import HalfSpread, QuoteHourSource
from optbt.structures.spec import StructureSpec

TH, FR = pd.Timestamp("2016-01-14"), pd.Timestamp("2016-01-15")
K = np.arange(1800, 2001, 5.0)


@pytest.fixture
def base(tmp_path):
    from optbt.pricing.bs import bs_price
    mk = tmp_path / "market"; mk.mkdir()
    pd.DataFrame(dict(Date=[TH, FR], Close=[1900., 1880.])).to_csv(mk / "SPX.csv", index=False)
    pd.DataFrame(dict(DATE=["01/14/2016", "01/15/2016"], SET=[1890., 1850.])).to_csv(mk / "SET.csv", index=False)
    for root in ("SPX", "SPXW"):
        (tmp_path / root).mkdir()
        rows, f = [], []
        for d in (TH, FR):
            if root == "SPX" and d == FR:
                continue
            for t in "CP":
                for k in K:
                    p = np.maximum(bs_price(1900., np.array([k]), 1.5 / 252, .2, 0., 0., np.array([t]))[0], 0.1)
                    b, a = int(round(p * 100)) - 5, int(round(p * 100)) + 5
                    rows.append([d, FR, t, k] + [b] * 7 + [a] * 7)
            f.append([d, 390, FR] + [1900.] * 7)
        if root == "SPX":
            f.append([FR, 390, pd.Timestamp("2016-02-19")] + [1900.] * 7)
            rows += [[FR, pd.Timestamp("2016-02-19"), t, k] + [100] * 7 + [110] * 7 for t in "CP" for k in K]
        pd.DataFrame(rows, columns=["day", "expiry", "type", "strike"] + [f"{c}{j}" for c in "ba" for j in range(7)]).to_parquet(tmp_path / root / "2016-01.parquet")
        pd.DataFrame(f, columns=["day", "end", "expiry"] + [f"F{j}" for j in range(7)]).to_parquet(tmp_path / f"{root}_fwd.parquet")
    return tmp_path


def sp(root, frac=0):
    return StructureSpec.from_dict(dict(root=root, legs=[dict(type="P", qty=-1, by="points", value=0), dict(type="P", qty=1, by="offset", ref=1, value=-100)],
                                        dte=dict(target=1, min=1, max=2), entry=dict(time="10:30"), fills=dict(spread_frac=frac, commission=0), size=dict(kind="contracts", value=1)))


@pytest.mark.parametrize("root,settle", [("SPXW", 1880.), ("SPX", 1850.)])
def test_monthlies_settle_on_the_morning_value_weeklies_on_the_close(base, root, settle):
    t = run_structure(sp(root), QuoteHourSource(base, root, base / "market")).trades
    assert len(t) == 1 and t.why[0] == "expiry" and t.exit[0] == FR and t.entry_m[0] == 60
    assert t.points[0] == pytest.approx(t.premium[0] - (1900 - settle), abs=1e-9)


def test_crossing_the_quoted_spread_costs_the_half_spread_on_both_legs(base):
    s = QuoteHourSource(base, "SPXW", base / "market")
    a, b = (run_structure(sp("SPXW", f), s).trades.premium[0] for f in (0, 1))
    assert a - b == pytest.approx(0.10, abs=1e-9)


def test_no_prices_after_the_last_trading_moment(base):
    w = QuoteHourSource(base, "SPXW", base / "market").view(FR, [FR])
    assert np.isfinite(w.path([(FR, "P", 1900.)])[0][0]).tolist() == [True] * 6 + [False]
    x = QuoteHourSource(base, "SPX", base / "market")
    assert FR not in x.expiries(FR)
    assert np.isnan(x.view(FR, [FR]).path([(FR, "P", 1900.)])[0]).all()


def test_morning_contracts_have_less_time_left(base):
    a, b = (QuoteHourSource(base, r, base / "market").view(TH, [FR]).left(FR, 0) for r in ("SPX", "SPXW"))
    assert b - a == pytest.approx(1 / 252)


def test_spread_of_the_trade_year():
    h = HalfSpread(dict(dte=[0, 3], mid=[1, 10], half=[[.1, .2], [.3, .4]], years={"2013": [[.5, .6], [.7, .8]]}))
    assert h(4, 10, 2013) == pytest.approx(.8) and h(4, 10, 2025) == pytest.approx(.4) and h(4, 10) == pytest.approx(.4)


def test_missing_expiry_session_settles_on_the_official_value_of_that_day(base):
    s = QuoteHourSource(base, "SPXW", base / "market")
    mon = pd.Timestamp("2016-01-19")
    s.settle[mon] = 1700.                                             # a later close that must not be used
    s.fw[mon] = s.fw.pop(FR).assign(day=mon, expiry=mon)              # Friday is missing from the data
    s._days = [TH, mon]
    view = s.view
    s.view = lambda d, e: view(d, e) if d == TH else (_ for _ in ()).throw(KeyError("no quotes"))
    t = run_structure(sp("SPXW"), s).trades
    assert len(t) == 1 and t.exit[0] == FR and t.points[0] == pytest.approx(t.premium[0] - 20, abs=1e-9)
