import numpy as np
import pandas as pd
import pytest

from optbt.intraday.data import build_session
from optbt.intraday.engine import Exec, run_session

DAY = pd.Timestamp("2026-03-02")
FREE = Exec(commission=0.0, hedge_bp=0.0)


def sess(quotes, F=100.0, settle=101.0, end=20, strike=100.0):
    """quotes: list of (cid, m, bid, ask, bsz, asz) for a call (0) and a put (1), both 0DTE"""
    c = pd.DataFrame(dict(cid=[0, 1], expiry=DAY, dte=0, type=["C", "P"], strike=strike))
    q = pd.DataFrame(quotes, columns=["cid", "m", "bid", "ask", "bsz", "asz"])
    fw = pd.DataFrame(dict(dte=0, m=np.arange(1, end + 1), F=np.broadcast_to(F, end)))
    return build_session("AAA", DAY, c, q, fw, settle, end=end)


class S:
    def __init__(self, plan, flat_by=15, hedge_every=0):
        self.plan, self.flat_by, self.hedge_every, self.seen = plan, flat_by, hedge_every, []

    def new_session(self, root, day): pass
    def active(self, m): return m in self.plan
    def on_minute(self, ctx): self.seen.append(ctx.m); return self.plan[ctx.m]


def go(s, plan, ex=FREE, **k):
    notes = []
    return run_session(s, S(plan, **k), 1e6, ex, {}, notes), notes


FULL = [(0, m, 1.0, 1.2, 50, 50) for m in range(1, 21)]


def test_decide_at_m_fill_at_next_minute_crossing_the_spread():
    q = [(0, m, 1.0 + m, 1.2 + m, 50, 50) for m in range(1, 21)]
    r, _ = go(sess(q), {3: {0: 2}})
    t = r["trades"]
    assert (t[0][1], t[0][3], t[0][4]) == (4, 2, 5.2)          # bought at the ask of minute 4
    assert (t[1][1], t[1][3], t[1][4]) == (15, -2, 16.0)       # flattened at the bid of flat_by
    assert r["nav"] - 1e6 == pytest.approx(200 * (16.0 - 5.2))
    assert r["pnl_o"] - r["cost_o"] == pytest.approx(r["nav"] - 1e6)


def test_stale_quote_does_not_fill():
    q = [(0, 1, 1.0, 1.2, 50, 50)] + [(0, m, 2.0, 2.2, 50, 50) for m in range(12, 21)]
    r, _ = go(sess(q), {8: {0: 1}})
    assert r["trades"][0][1] == 12 and r["trades"][0][4] == pytest.approx(2.2)


def test_displayed_size_caps_the_fill_and_the_rest_is_worked():
    q = [(0, m, 1.0, 1.2, 50, 3) for m in range(1, 21)]
    r, _ = go(sess(q), {3: {0: 7}})
    assert [x[3] for x in r["trades"][:3]] == [3, 3, 1]


def test_commission_and_slippage():
    r, _ = go(sess(FULL), {3: {0: 1}}, ex=Exec(commission=0.65, slippage=0.01, hedge_bp=0))
    assert r["nav"] - 1e6 == pytest.approx(-100 * 0.2 - 2 * 0.65 - 2 * 1.0)


def test_unclosable_zero_dte_settles_on_the_official_close():
    q = [(0, m, 1.0, 1.2, 50, 50) for m in range(1, 8)]          # quotes vanish after minute 7
    r, _ = go(sess(q, settle=103.0), {3: {0: 1}})
    assert r["trades"][-1][7] == "expiry" and r["nav"] - 1e6 == pytest.approx(100 * (3.0 - 1.2))


def test_zero_bid_cannot_be_sold():
    q = [(0, m, 0.0, 0.05, 0, 50) for m in range(1, 21)]
    r, _ = go(sess(q, settle=99.0), {3: {0: -1}})
    assert r["n"] == 0


def test_hedge_offsets_a_deep_call():
    F = np.r_[np.full(8, 110.0), np.full(12, 112.0)]
    q = [(0, m, F[m - 1] - 100.0, F[m - 1] - 100.0, 50, 50) for m in range(1, 21)]
    r, _ = go(sess(q, F=F, settle=112.0), {2: {0: 1}}, hedge_every=1)
    assert r["pnl_o"] == pytest.approx(200.0) and r["pnl_h"] == pytest.approx(-200.0, abs=1.0)
    assert r["nav"] - 1e6 == pytest.approx(0.0, abs=1.0)


def test_changing_the_future_never_changes_the_past():
    from optbt.intraday.strategies import REGISTRY
    rng = np.random.default_rng(1)
    end = 390
    F = 100 + np.cumsum(rng.normal(0, 0.05, end))
    ks = np.arange(95, 106, 1.0)
    def mk(F, bump):
        c, q = [], []
        for ty in "CP":
            for k in ks:
                cid = len(c); c.append((cid, DAY, 0, ty, k))
                for m in range(1, end + 1):
                    intr = max(F[m - 1] - k, 0) if ty == "C" else max(k - F[m - 1], 0)
                    v = intr + 1.0 * np.exp(-abs(F[m - 1] - k)) * np.sqrt((end - m + 1) / end) + (bump if m > 200 else 0)
                    q.append((cid, m, round(v, 2), round(v + 0.02, 2), 500, 500))
        c = pd.DataFrame(c, columns=["cid", "expiry", "dte", "type", "strike"])
        q = pd.DataFrame(q, columns=["cid", "m", "bid", "ask", "bsz", "asz"])
        return build_session("AAA", DAY, c, q, pd.DataFrame(dict(dte=0, m=np.arange(1, end + 1), F=F)), 100.0)
    G = F.copy(); G[200:] += 3.0
    a, b = mk(F, 0.0), mk(G, 0.7)
    for key, cls in REGISTRY.items():
        ra = run_session(a, cls(root="AAA"), 1e6, Exec(), {}, [])
        rb = run_session(b, cls(root="AAA"), 1e6, Exec(), {}, [])
        np.testing.assert_array_equal(ra["path"][:201], rb["path"][:201], err_msg=key)
        assert ra["n"] > 0, key
        assert not np.array_equal(ra["path"], rb["path"]), key


def test_latency_zero_is_refused():
    with pytest.raises(ValueError):
        Exec(latency=0)


def test_entry_is_hedged_at_its_own_fill_and_only_the_residual_after_flat():
    F = np.full(20, 110.0)
    q = [(0, m, 10.0, 10.0, 50, 50) for m in range(1, 21)]
    r, _ = go(sess(q, F=F, settle=110.0), {4: {0: 1}}, ex=Exec(commission=0, hedge_bp=1.0), hedge_every=10)
    # deep call bought at m=5 with its hedge (100 sh x $110 x 1bp = $1.10), both closed at flat_by=15
    assert r["cost_h"] == pytest.approx(2 * 1.10, abs=0.02)
    q = [(0, m, 10.0 if m < 14 else 0.0, 10.0, 50, 50) for m in range(1, 21)]   # cannot be sold at flat_by
    G = np.r_[np.full(17, 110.0), np.full(3, 105.0)]
    r, _ = go(sess(q, F=G, settle=105.0), {4: {0: 1}}, ex=Exec(commission=0, hedge_bp=0), hedge_every=10)
    assert r["pnl_h"] == pytest.approx(500.0, abs=5.0)        # the stuck leg stays hedged into the drop


def test_stale_forward_is_not_shown_to_the_strategy():
    c = pd.DataFrame(dict(cid=[0], expiry=DAY, dte=0, type=["C"], strike=100.0))
    q = pd.DataFrame([(0, 1, 1.0, 1.1, 5, 5)], columns=["cid", "m", "bid", "ask", "bsz", "asz"])
    s = build_session("AAA", DAY, c, q, pd.DataFrame(dict(dte=0, m=[1, 2], F=[100.0, 101.0])), 100.0, end=20)
    from optbt.intraday.engine import MinuteContext
    assert MinuteContext(s, 7, 1e6, {}, {}, {}).forward() == 101.0
    assert np.isnan(MinuteContext(s, 8, 1e6, {}, {}, {}).forward())
