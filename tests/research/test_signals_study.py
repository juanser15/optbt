import pandas as pd
import pytest

from optbt.engine.loop import run
from optbt.research.registry import Registry
from optbt.research.studies.signals import HYPOTHESES, START, preregister_study, run_study, strategies, with_ranks
from optbt.signals.surface import surface_features


def test_rebuilt_D1_equals_golden_on_study_features(daily_store, legacy_market, rolls, spyth_root, golden):
    F = pd.read_parquet(spyth_root / "sg_features.parquet")
    snap = pd.Series(daily_store.calendar, index=daily_store.calendar.normalize())
    F.index = pd.DatetimeIndex(snap.reindex(F.index).values)
    s = strategies(F, rolls)["D1_size"]
    res = run(s, daily_store, legacy_market, start=START, close_at_end=False)
    assert abs(res.daily.ret.sum() - golden["sg_D1_size_sum_ret"]) < 1e-9


def test_causal_study_runs_and_registers(daily_store, legacy_market, rolls, tmp_path, spyth_root, monkeypatch):
    import optbt.engine.loop as loop
    monkeypatch.setattr(loop, "code_version", lambda: "abc1234")
    import pickle
    legacy = {k: float(v[0].ret.sum()) for k, v in pickle.load(open(spyth_root / "sg_results.pkl", "rb"))["RES"].items()}
    F = with_ranks(surface_features(daily_store, legacy_market))
    reg = Registry(tmp_path / "reg.jsonl")
    with pytest.raises(KeyError, match="preregist"):  # the study refuses to run without a prior registration
        run_study(daily_store, legacy_market, reg, F, rolls, version="vT", legacy=legacy)
    preregister_study(reg, daily_store, legacy_market, F, rolls, version="vT")
    out = run_study(daily_store, legacy_market, reg, F, rolls, version="vT", legacy=legacy)
    assert set(out.name) == {"S_P10_delta", "D0_P10_const_prem", "D1_size", "D2_skew", "D2b_rel_skew", "D3_term"}
    assert (out.violations == 0).all()
    t = reg.table()
    assert set(t[t.tag == "posthoc"].name) == {"D2b_rel_skew-vT"}
    assert (t[(t.tag == "prereg")].groupby("name").status.apply(set) == {"pending", "done"}).all()
    done = t[(t.tag == "prereg") & (t.status == "done")].set_index("name")
    for n, row in out.set_index("name").iterrows():  # pass/fail comes from the registry's own evaluation
        if HYPOTHESES[n][0] == "prereg":
            assert done.loc[f"{n}-vT", "passed"] == (row.passed if HYPOTHESES[n][2] else None)
    d1 = out.set_index("name").loc["D1_size"]
    assert pd.notna(d1.legacy_sum_ret) and d1.ci_lo <= d1.ann_ret_diff_vs_D0 <= d1.ci_hi


def test_daily_returns_match_direct_runs(daily_store, legacy_market, rolls):
    from optbt.research.studies.signals import daily_returns
    F = with_ranks(surface_features(daily_store, legacy_market))
    R = daily_returns(daily_store, legacy_market, F, rolls)
    assert set(R.columns) == set(HYPOTHESES)
    S = strategies(F, rolls)
    for n in ("D0_P10_const_prem", "D3_term"):
        res = run(S[n], daily_store, legacy_market, start=START)
        r = res.daily.ret.groupby(res.daily.index.normalize()).sum()
        assert (R[n].dropna() - r).abs().max() < 1e-12 and R[n].dropna().index.equals(r.index)
