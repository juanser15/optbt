import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.metrics.episodes import calm_budget_k, episode_payoff, episodes
from optbt.metrics.standard import benchmark, standard
from optbt.spec.strategy import Contracts, FromSchedule, Leg, Strategy

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def p10(daily_store, legacy_market, rolls):
    return run(Strategy("SPY", rolls, (Leg("P", delta=-0.10),), FromSchedule(), Contracts(1)), daily_store, legacy_market)


@pytest.fixture(scope="module")
def days(p10):
    return pd.DatetimeIndex(p10.daily.index.normalize().unique())


def test_episodes_match_study(legacy_market, days):
    ep = episodes(legacy_market.close_series.reindex(days).ffill())
    assert list(ep.peak.dt.strftime("%Y-%m-%d")) == ["2015-05-21", "2018-01-26", "2018-09-20", "2020-02-19", "2022-01-03"]
    assert (ep.depth < -0.10).all() and (ep.hit10 <= ep.trough).all() and (ep.t63 > ep.trough).all()
    assert list(ep.columns[:6]) == ["name", "peak", "trough", "hit10", "t63", "depth"]


def test_golden_P10_covid_payoff(p10, legacy_market, days, golden):
    r = p10.daily.ret.groupby(p10.daily.index.normalize()).sum().reindex(days).fillna(0.0)
    ep = episodes(legacy_market.close_series.reindex(days).ffill())
    k = calm_budget_k(r, ep, budget=0.01)
    assert abs(k - golden["ts_P10_hold_k"]) < 1e-9
    covid = ep[ep.peak == pd.Timestamp("2020-02-19")].iloc[0]
    assert abs(episode_payoff((r * k).cumsum(), covid) - golden["ts_P10_hold_covid_payoff"]) < 1e-9


def test_standard_metrics(p10, legacy_market, days):
    r = p10.daily.ret.groupby(p10.daily.index.normalize()).sum()
    spy, cash = benchmark(legacy_market, r.index)
    m = standard(r, spy, cash, p10.ledger)
    assert set(m) >= {"cagr", "vol", "sharpe", "max_dd", "n_option_trades", "n_stock_trades", "costs_paid"}
    # ret is the overlay P&L over notional (already an excess return); the account holds the notional in T-bills
    acct = cash.reindex(r.index).fillna(0.0) + r
    eq = (1 + acct).cumprod()
    assert m["max_dd"] == pytest.approx(float((eq / eq.cummax() - 1).min()), abs=1e-12)
    assert m["sharpe"] == pytest.approx(float(r.mean() / r.std() * np.sqrt(252)), abs=1e-12)
    assert m["cagr"] == pytest.approx(float(eq.iloc[-1] ** (365.25 / (r.index[-1] - r.index[0]).days) - 1), abs=1e-12)
    # snapshot-stamped input is aggregated to days, not misaligned with cash
    m2 = standard(p10.daily.ret, spy, cash, p10.ledger)
    assert m2["sharpe"] == pytest.approx(m["sharpe"], abs=1e-12) and m2["cagr"] == pytest.approx(m["cagr"], abs=1e-12)
    assert m["n_option_trades"] == 274 and m["n_stock_trades"] == 0
    assert m["costs_paid"] == pytest.approx(p10.ledger.cost.sum(), abs=1e-9)
    assert m["vol"] > 0 and m["cagr"] < 0.02


def _strategy_file(tmp_path: Path) -> Path:
    f = tmp_path / "p10_short.py"
    f.write_text(
        "from optbt.spec.strategy import Contracts, FromSchedule, Leg, RollDates, Strategy\n"
        "strategy = Strategy('SPY', RollDates(('2015-03-02', '2015-04-01'), ('2015-06-19', '2015-07-17')),\n"
        "                    (Leg('P', delta=-0.10),), FromSchedule(), Contracts(1))\n")
    return f


def test_cli_writes_versioned_dir(tmp_path, store_root):
    f = _strategy_file(tmp_path)
    out = tmp_path / "runs" / "p10-short-v1"
    cmd = [sys.executable, "-m", "optbt.cli", "run", str(f), "--out", str(out), "--store", str(store_root)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    for name in ("daily.parquet", "ledger.parquet", "events.parquet", "meta.json", "metrics.json"):
        assert (out / name).exists(), name
    meta, met = json.loads((out / "meta.json").read_text()), json.loads((out / "metrics.json").read_text())
    assert {"data_version", "config_hash", "code_version"} <= set(meta)
    assert {"cagr", "sharpe", "vol", "max_dd", "n_option_trades"} <= set(met)
    again = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert again.returncode != 0 and "exists" in again.stderr
    bad = subprocess.run(cmd[:-4] + ["--out", str(tmp_path / "runs" / "noversion"), "--store", str(store_root)],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and "-vN" in bad.stderr
