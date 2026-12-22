from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from optbt.metrics.nav import nav_account

T = pd.date_range("2020-01-01", periods=5, freq="D")


def res(pnl, cost, open_cost, notional, rolls=(0, 3), hedge=None, stk_cost=None):
    d = pd.DataFrame(dict(opt_pnl=pnl, opt_cost=cost, stk_pnl=0.0, stk_cost=stk_cost or [0.0] * 5, notional=notional), index=T)
    L = pd.DataFrame([dict(ts=T[i], reason="open", cost=open_cost[i]) for i in rolls])
    ev = pd.DataFrame([dict(ts=T[i], kind="roll", detail="") for i in rolls])
    return NS(daily=d, ledger=L, events=ev, extra=dict(hedge_shares=pd.Series(hedge or [0.0] * 5, index=T)))


def test_scale_changes_only_at_rolls_and_splits_roll_day_costs():
    r = res([0, 10, 10, 20, 30], [1, 0, 0, 3, 0], {0: 1, 3: 2}, [100, 100, 100, 200, 200])
    f = nav_account(r, 1000)
    assert f.scale.tolist()[:3] == [10, 10, 10]
    # day 0: 1000 - 10*1; days 1-2: +100 each; day 3: old book +200 - 10*(3-2), then resize on 1380/200
    assert f.nav.iloc[2] == pytest.approx(1190)
    assert f.scale.iloc[3] == pytest.approx(1380 / 200)
    assert f.nav.iloc[3] == pytest.approx(1380 - 6.9 * 2)
    assert f.nav.iloc[4] == pytest.approx(1380 - 13.8 + 6.9 * 30)
    assert (1 + f.ret).prod() * 1000 == pytest.approx(f.nav.iloc[-1])


def test_whole_contracts_round_down():
    f = nav_account(res([0] * 5, [0] * 5, {0: 0, 3: 0}, [300] * 5), 1000, whole=True)
    assert f.scale.iloc[0] == 3


def test_hedge_resize_at_a_roll_is_charged():
    # unit hedge constant at 50 shares, bought day 0 for $5: at the resize only the change in shares is paid for
    r = res([0, 100, 0, 0, 0], [0] * 5, {0: 0, 3: 0}, [1000] * 5, hedge=[50.0] * 5, stk_cost=[5.0, 0, 0, 0, 0])
    f = nav_account(r, 1000)
    dn = f.scale.iloc[3] - f.scale.iloc[2]
    assert dn > 0 and f.cost.iloc[3] == pytest.approx(0.1 * 50 * dn)


def test_ruin_stops_the_account():
    f = nav_account(res([0, -200, 500, 0, 0], [0] * 5, {0: 0, 3: 0}, [100] * 5), 1000)
    assert f.attrs["exhausted"] and f.nav.iloc[1:].eq(0).all()


def test_keep_does_not_resize():
    r = res([0, 10, 10, 20, 30], [0] * 5, {0: 0, 3: 0}, [100, 100, 100, 50, 50])
    r.events.loc[1, "kind"] = "keep"
    assert nav_account(r, 1000).scale.eq(10).all()
