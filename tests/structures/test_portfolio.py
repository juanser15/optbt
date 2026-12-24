import numpy as np
import pandas as pd
import pytest

from optbt.structures import portfolio as PF
from optbt.structures.market import MarketData
from optbt.structures.spec import StructureError, StructureSpec

D = pd.bdate_range("2026-01-05", periods=40)


@pytest.fixture
def mk(tmp_path):
    (tmp_path / "assets").mkdir(); (tmp_path / "signals").mkdir()
    g = np.random.default_rng(3)
    for t, v in (("SPY", .01), ("IEF", .003)):
        c = 100 * np.cumprod(1 + g.normal(0, v, 41)); o = c * (1 + g.normal(0, v / 3, 41))
        pd.DataFrame(dict(date=D.insert(0, D[0] - pd.Timedelta(days=3)), open=o, close=c, adj=c)).to_csv(tmp_path / "assets" / f"{t}.csv", index=False)
    off = np.r_[np.zeros(20), np.ones(10), np.zeros(10)]
    pd.DataFrame(dict(date=D - pd.offsets.BDay(1), value=off)).to_csv(tmp_path / "signals" / "s.csv", index=False)
    return tmp_path


B = dict(risk="SPY", safe="IEF", on=.5, off=0, signal="file:s", op=">", value=.5, cost_bp=0)


def test_full_weight_is_the_fund_and_the_signal_moves_to_the_safe_one_at_the_open(mk):
    A, M = PF.Assets(mk), MarketData(mk)
    r, off = PF.base_returns(A, M, D, dict(B, on=1, signal=""))
    assert np.allclose(r[1:], A.ret("SPY", D)[1:]) and not off.any()
    assert r.iloc[0] == pytest.approx(A.get("SPY").a[D[0]] / A.get("SPY").o[D[0]] - 1)          # first day: bought at the open
    r, off = PF.base_returns(A, M, D, dict(B, on=1))
    assert off.sum() == 10 and np.allclose(r[21:30], A.ret("IEF", D)[21:30])
    S, X, d, p = A.get("SPY"), A.get("IEF"), D[20], D[19]
    assert r[d] == pytest.approx(S.o[d] / S.a[p] * X.a[d] / X.o[d] - 1)


def test_the_past_does_not_depend_on_later_data(mk):
    r0, _ = PF.base_returns(PF.Assets(mk), MarketData(mk), D, B)
    f = mk / "assets" / "SPY.csv"; x = pd.read_csv(f); x.loc[31:, ["open", "close", "adj"]] *= 1.3; x.to_csv(f, index=False)
    s = mk / "signals" / "s.csv"; y = pd.read_csv(s); y.loc[30:, "value"] = 1 - y.loc[30:, "value"]; y.to_csv(s, index=False)
    r1, _ = PF.base_returns(PF.Assets(mk), MarketData(mk), D, B)
    assert (r0[:30] == r1[:30]).all() and not np.allclose(r0[30:], r1[30:])


def test_overlay_adds_its_multiple_and_the_grid_agrees(mk):
    A, M = PF.Assets(mk), MarketData(mk)
    o = pd.Series(np.random.default_rng(1).normal(0, .002, 40), D); t = pd.DataFrame(dict(entry=D[:7]))
    r = PF.combine(A, M, [("x", o, 3, t)], B, ["SPY"], grid_w=(.5,), grid_k=(3, 6))
    q = PF.base_returns(A, M, D, B)[0] + 3 * o
    p = r["rows"][0]
    assert p["eq"][-1] == pytest.approx((1 + q).prod() - 1, abs=1e-6) and p["trades"] == 7
    assert r["grid"][0]["cagr"] == pytest.approx(p["cagr"]) and r["grid"][1]["vol"] > r["grid"][0]["vol"]
    assert [x["name"] for x in r["rows"]] == ["Portfolio", "Base only", "Overlays only", "SPY"]


def test_errors(mk):
    A, M = PF.Assets(mk), MarketData(mk)
    with pytest.raises(StructureError, match="no price file"): PF.combine(A, M, [], dict(B, risk="QQQ"))
    with pytest.raises(StructureError, match="no value for"): PF.base_returns(A, M, D.insert(40, pd.Timestamp("2026-06-01")), B)
    with pytest.raises(StructureError, match="weights"): PF.base_returns(A, M, D, dict(B, on=3))


def test_combo_legs_are_the_frozen_rule():
    a, b = [StructureSpec.from_dict(dict(d, root="SPXW")) for _, d in PF.combo_specs()]
    assert (a.dte, b.dte, a.size, b.size) == (0, 2, 1.0, .5) and a.entry_m == b.entry_m == 270 and len(b.filters) == 2
    c = PF.combo_specs(True)[2][1]
    assert len(PF.combo_specs()) == 2 and c["dte"]["target"] == 14 and c["size"]["value"] == .2 and [f["var"] for f in c["filters"]] == ["file:mgex-v1-percentil"]


def test_combo_ivrv_and_split_legs():
    S = dict(PF.combo_specs(True, True, True)); T = {n: StructureSpec.from_dict(dict(d, root="SPXW")) for n, d in S.items()}
    assert [t.entry_m for t in T.values()] == [270, 330, 270, 270, 90, 150, 210]
    assert abs(sum(t.size for n, t in T.items() if "iv-rv" in n) - 1) < 1e-9 and sum(t.size for n, t in T.items() if "risk-off" in n) == 1.0
    assert all(d["filters"] == [dict(var="file:implicita-vs-realizada-percentil", op="<", value=33.33)] for n, d in S.items() if "iv-rv" in n)


def test_combo_cap_and_hedge_legs():
    S = dict(PF.combo_specs(True, True, True, True, True)); T = {n: StructureSpec.from_dict(dict(d, root="SPXW")) for n, d in S.items()}
    assert len(T) == 9 and [t.when_mult for n, t in T.items() if n.endswith("cap")] == [.75] * 5
    ro, iv = T["combo 0dte risk-off 14h cap"], T["combo 0dte iv-rv 11h cap"]
    assert ro.when == iv.filters and iv.when == ro.filters                      # each one shrinks when the other also trades
    h = [t for n, t in T.items() if "hedge" in n]
    assert [t.entry_m for t in h] == [30, 90] and all(l.qty == 1 and l.value == .1 for t in h for l in t.legs) and h[0].size == 18 and h[0].size_kind == "notional"
    assert not any("when" in d["size"] for _, d in PF.combo_specs(True, True, True, True))


def _signals(p, hmm, gex, iv):
    (p / "signals").mkdir(exist_ok=True); d = pd.bdate_range("2026-01-05", periods=5)
    for n, x in (("regime", hmm), ("mgex-v1-percentil", gex), ("implicita-vs-realizada-percentil", iv)): pd.DataFrame(dict(date=d, value=[50 if n != "regime" else 0] * 4 + [x])).to_csv(p / "signals" / f"{n}.csv", index=False)
    pd.DataFrame(dict(Date=d, SPX=5000., VIX=15., VIX3M=17.)).to_csv(p / "indicators.csv", index=False); return MarketData(p)


@pytest.mark.parametrize("hmm,gex,iv,want", [
    (1, 10, 5, [("11:00", "Sell", .25), ("12:00", "Sell", .25), ("13:00", "Sell", .25), ("14:00", "Sell", .375), ("15:00", "Sell", .375)]),
    (0, 50, 90, [("10:00", "Buy", None), ("11:00", "Buy", None), ("14:00", "Sell", .5), ("14:00", "Sell", .2)]),
    (0, 10, 50, []),
    (1, 80, 50, [("14:00", "Sell", .5), ("14:00", "Sell", .2), ("15:00", "Sell", .5)])])
def test_plan_turns_the_readings_into_orders(tmp_path, hmm, gex, iv, want):
    r = PF.plan(_signals(tmp_path, hmm, gex, iv), account=1e6)
    assert r["asof"] == "2026-01-09" and r["session"] == "2026-01-12" and not r["old"]
    assert [(o["time"], o["side"], round(o["risk_pct"], 4) if "risk_pct" in o else None) for o in r["orders"]] == want
    if iv == 90: assert r["orders"][0]["contracts"] == pytest.approx(180000 / 500000)

