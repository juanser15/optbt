"""Pluggable data sources: registry, conformance of every built-in source, provider-agnostic pipeline, YAML config."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from optbt.data import pipeline as pl
from optbt.data import sources as src
from optbt.data.adapters import databento as legacy
from optbt.data.contract import validate_chain

FX = Path(__file__).resolve().parents[1] / "fixtures"
DEF = FX / "databento_spy_20251208_definition.parquet"
Q = FX / "databento_spy_20251208_cbbo1m.parquet"
SPOT = FX / "ext_spy_1min_20251208.csv"
BIL = FX / "ext_bil_1day_2025q4.csv"
BILDIV = FX / "ext_bil_div_hist.json"
SPYDIV = FX / "ext_spy_div_hist.json"
DAY = pd.Timestamp("2025-12-08")


def _std_inputs():
    spot = src.create("spot", {"source": "bars_file", "path": str(SPOT), "ts_col": "datetime", "close_col": "close",
                               "label": "start"})
    rate = src.create("rate", {"source": "tbill_etf", "prices": str(BIL), "dividends": str(BILDIV), "window": 21})
    divs = src.create("dividends", {"source": "exdate_history", "path": str(SPYDIV)})
    return spot, rate, divs


def _dbn_parquet():
    return src.create("chain", {"source": "databento_parquet", "underlying": "SPY",
                                "definition": str(DEF), "cbbo": str(Q)})


# ---- registry --------------------------------------------------------------------------------------------------
def test_registry_lists_builtins():
    av = src.available()
    for kind, name in [("chain", "databento_parquet"), ("chain", "databento_dbn"), ("chain", "tabular_quotes"),
                       ("chain", "cboe"), ("spot", "bars_file"), ("rate", "constant"), ("rate", "tbill_etf"),
                       ("rate", "series_file"), ("dividends", "none"), ("dividends", "constant_yield"),
                       ("dividends", "exdate_history")]:
        assert name in av[kind], (kind, name)


def test_registry_unknown_source_names_alternatives():
    with pytest.raises(KeyError, match="constant"):
        src.create("rate", {"source": "nope"})


def test_user_can_register_a_source():
    @src.register("rate", "test_flat_3pct")
    class Flat:
        def __init__(self, **kw):
            pass

        def rate(self, day):
            return 0.03

        def asof(self, day):
            return pd.Timestamp(day) - pd.Timedelta("1D")

        def describe(self):
            return {"source": "test_flat_3pct"}

    assert src.create("rate", {"source": "test_flat_3pct"}).rate(DAY) == 0.03


# ---- spot conformance ------------------------------------------------------------------------------------------
def test_spot_bar_label_start_vs_end(tmp_path):
    s_start = src.create("spot", {"source": "bars_file", "path": str(SPOT), "ts_col": "datetime", "label": "start"})
    bars = pd.read_csv(SPOT, parse_dates=["datetime"])
    bars["datetime"] = bars.datetime + pd.Timedelta("1min")  # relabel as bar END
    p = tmp_path / "end.csv"
    bars.to_csv(p, index=False)
    s_end = src.create("spot", {"source": "bars_file", "path": str(p), "ts_col": "datetime", "label": "end"})
    grid = pd.DatetimeIndex([DAY + pd.Timedelta("10h30min"), DAY + pd.Timedelta("15h30min")])
    pd.testing.assert_series_equal(s_start.at(grid), s_end.at(grid))


def test_spot_no_lookahead(tmp_path):
    grid = pd.DatetimeIndex([DAY + pd.Timedelta("12h30min")])
    s = src.create("spot", {"source": "bars_file", "path": str(SPOT), "ts_col": "datetime"})
    bars = pd.read_csv(SPOT, parse_dates=["datetime"])
    bars.loc[bars.datetime >= grid[0], "close"] *= 2
    p = tmp_path / "pert.csv"
    bars.to_csv(p, index=False)
    s2 = src.create("spot", {"source": "bars_file", "path": str(p), "ts_col": "datetime"})
    assert s.at(grid).iloc[0] == s2.at(grid).iloc[0]


# ---- rates -----------------------------------------------------------------------------------------------------
def test_rate_constant_and_series_file(tmp_path):
    assert src.create("rate", {"source": "constant", "value": 0.04}).rate(DAY) == 0.04
    p = tmp_path / "dtb3.csv"
    pd.DataFrame({"date": ["2025-12-04", "2025-12-05", "2025-12-08"], "value": [3.70, 3.66, 9.99]}).to_csv(p, index=False)
    r = src.create("rate", {"source": "series_file", "path": str(p), "units": "percent"})
    assert r.rate(DAY) == pytest.approx(np.log1p(0.0366))  # same-day print (9.99) is not yet known
    assert r.asof(DAY) == pd.Timestamp("2025-12-05")


def test_tbill_etf_matches_legacy():
    _, rate, _ = _std_inputs()
    ext = legacy.ExternalInputs.from_files(str(SPOT), str(BIL), str(BILDIV), str(SPYDIV))
    assert rate.rate(DAY) == ext.rate(DAY) and rate.asof(DAY) == ext.rate_asof(DAY)


# ---- dividends -------------------------------------------------------------------------------------------------
def test_dividend_sources():
    ts = pd.Series([DAY + pd.Timedelta("15h30min")] * 2)
    exp = np.array(["2025-12-12", "2026-01-16"])
    S, T = np.array([680.0, 680.0]), np.array([4.02 / 365, 39.02 / 365])
    assert np.all(src.create("dividends", {"source": "none"}).q(ts, exp, S, T, 0.04) == 0)
    assert np.all(src.create("dividends", {"source": "constant_yield", "value": 0.013}).q(ts, exp, S, T, 0.04) == 0.013)
    q = src.create("dividends", {"source": "exdate_history", "path": str(SPYDIV)}).q(ts, exp, S, T, 0.04)
    assert q[0] == 0 and q[1] > 0  # Dec-19 ex-date falls only inside the January expiry


# ---- quote sources: conformance + provider independence --------------------------------------------------------
def _tabular_copy(tmp_path) -> dict:
    """The same real quotes re-expressed as a flat vendor-agnostic table (one row per contract per minute)."""
    d = legacy.read_definitions(str(DEF), "SPY")
    q = legacy.read_cbbo(str(Q), d.instrument_id.values).merge(d, on="instrument_id")
    flat = q[["ts", "root", "expiry", "type", "strike", "bid", "ask", "bid_sz", "ask_sz"]].rename(
        columns={"ts": "quote_time", "type": "cp", "bid_sz": "bsize", "ask_sz": "asize"})
    p = tmp_path / "flat.parquet"
    flat.to_parquet(p, index=False)
    return {"source": "tabular_quotes", "underlying": "SPY", "path": str(p),
            "columns": {"ts": "quote_time", "type": "cp", "bid_sz": "bsize", "ask_sz": "asize"}, "ts_label": "end"}


@pytest.mark.parametrize("kind", ["databento_parquet", "tabular"])
def test_quote_source_conformance(kind, tmp_path):
    s = _dbn_parquet() if kind == "databento_parquet" else src.create("chain", _tabular_copy(tmp_path))
    assert DAY in list(s.days())
    defs, quotes = s.load(DAY)
    assert set(pl.DEF_COLUMNS) <= set(defs.columns) and set(pl.QUOTE_COLUMNS) <= set(quotes.columns)
    assert defs.instrument_id.is_unique
    assert quotes.ts.dt.tz is None and (quotes.ts.dt.normalize() == DAY).all()
    both = quotes.dropna(subset=["bid", "ask"])
    assert (both.bid <= both.ask).all()
    assert isinstance(s.describe(DAY), dict)


def test_pipeline_is_provider_agnostic(tmp_path):
    spot, rate, divs = _std_inputs()
    a = pl.build_chain(*_dbn_parquet().load(DAY), spot, rate, divs, clock="all")
    b = pl.build_chain(*src.create("chain", _tabular_copy(tmp_path)).load(DAY), spot, rate, divs, clock="all")
    cols = [c for c in a.columns if c != "instrument_id"]  # ids are provider-specific
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), b[cols].reset_index(drop=True), check_categorical=False)


def test_pipeline_matches_legacy_adapter():
    spot, rate, divs = _std_inputs()
    new = pl.build_chain(*_dbn_parquet().load(DAY), spot, rate, divs, clock="all")
    ext = legacy.ExternalInputs.from_files(str(SPOT), str(BIL), str(BILDIV), str(SPYDIV))
    d = legacy.read_definitions(str(DEF), "SPY")
    old = legacy.build_chain(d, legacy.read_cbbo(str(Q), d.instrument_id.values), ext, clock="all")
    pd.testing.assert_frame_equal(new, old, check_categorical=False)


# ---- config + CLI ----------------------------------------------------------------------------------------------
def _config(tmp_path, clocks=("all",)) -> Path:
    import yaml
    cfg = {"underlying": "SPY", "out": str(tmp_path / "store"), "clocks": list(clocks), "days": ["2025-12-08"],
           "chain": {"source": "databento_parquet", "definition": str(DEF), "cbbo": str(Q)},
           "spot": {"source": "bars_file", "path": str(SPOT), "ts_col": "datetime", "label": "start"},
           "rate": {"source": "tbill_etf", "prices": str(BIL), "dividends": str(BILDIV)},
           "dividends": {"source": "exdate_history", "path": str(SPYDIV)}}
    p = tmp_path / "ingest.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_config_ingest_writes_readable_store(tmp_path):
    from optbt.data.store import ChainStore
    res = pl.ingest_config(str(_config(tmp_path, ("all", "daily"))))
    assert [r["clock"] for r in res] == ["all", "daily"]
    store = tmp_path / "store"
    man = json.loads((store / "underlying=SPY" / "clock=all" / "manifest.json").read_text())
    day = man[0]["days"][0]
    assert day["sources"]["chain"]["source"] == "databento_parquet" and day["sources"]["rate"]["source"] == "tbill_etf"
    validate_chain(pd.read_parquet(store / "underlying=SPY" / "clock=all" / "year=2025" / "part.parquet"))
    cs = ChainStore(str(store), clock="daily")
    assert cs.pick(DAY + pd.Timedelta("15h30min"), "2025-12-19", "P", -0.30) is not None


def test_config_store_equals_legacy_ingest(tmp_path):
    pl.ingest_config(str(_config(tmp_path)))
    ext = legacy.ExternalInputs.from_files(str(SPOT), str(BIL), str(BILDIV), str(SPYDIV))
    legacy.ingest_day(str(DEF), str(Q), ext, str(tmp_path / "old"), clock="all")
    a = pd.read_parquet(tmp_path / "store" / "underlying=SPY" / "clock=all" / "year=2025" / "part.parquet")
    b = pd.read_parquet(tmp_path / "old" / "underlying=SPY" / "clock=all" / "year=2025" / "part.parquet")
    pd.testing.assert_frame_equal(a, b, check_categorical=False)


def test_cli_ingest(tmp_path):
    from optbt.cli import main
    assert main(["ingest", "--config", str(_config(tmp_path))]) == 0
    assert (tmp_path / "store" / "underlying=SPY" / "clock=all" / "year=2025" / "part.parquet").exists()


def test_cboe_through_config(tmp_path):
    import yaml
    cfg = {"underlying": "SPY", "out": str(tmp_path / "s"), "clocks": ["daily"],
           "chain": {"source": "cboe", "files": [str(FX / "cboe_2015-11-25_27.parquet")]}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    pl.ingest_config(str(p))
    df = pd.read_parquet(tmp_path / "s" / "underlying=SPY" / "clock=daily" / "year=2015" / "part.parquet")
    assert set(df.iv_source) == {"vendor"} and len(df) > 0


def test_spot_carries_last_close_within_max_age(tmp_path):
    bars = pd.read_csv(SPOT, parse_dates=["datetime"])
    bars = bars[bars.datetime < DAY + pd.Timedelta("13h")]  # stock stops at 13:00 (half-day style)
    p = tmp_path / "half.csv"
    bars.to_csv(p, index=False)
    s = src.create("spot", {"source": "bars_file", "path": str(p), "ts_col": "datetime", "max_age": "15min"})
    g = pd.DatetimeIndex([DAY + pd.Timedelta(x) for x in ("13h", "13h15min", "13h16min")])
    v = s.at(g)
    last = bars.close.iloc[-1]
    assert v.iloc[0] == last and v.iloc[1] == last and np.isnan(v.iloc[2])  # 16 min stale -> missing


def test_series_file_tbill_discount_basis(tmp_path):
    p = tmp_path / "dtb3.csv"
    pd.DataFrame({"date": ["2025-12-05"], "value": [3.62]}).to_csv(p, index=False)
    r = src.create("rate", {"source": "series_file", "path": str(p), "units": "tbill_discount", "days": 91})
    price = 1 - 0.0362 * 91 / 360
    assert r.rate(DAY) == pytest.approx(-np.log(price) / (91 / 365), abs=1e-15)
    assert r.rate(DAY) > 0.0362  # discount basis understates the money yield


def test_day_stats_reports_option_implied_rate():
    spot, rate, divs = _std_inputs()
    defs, q = _dbn_parquet().load(DAY)
    ch = pl.build_chain(defs, q, spot, rate, divs, clock="all")
    st = pl.day_stats(ch, defs)
    assert 0.02 < st["implied_rate_2w_3m"] < 0.07  # QA only: funding rate implied by parity, never used to price
