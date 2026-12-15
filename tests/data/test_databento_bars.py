import pandas as pd

from optbt.data.adapters.databento_bars import map_rows


def test_join_is_on_day_and_id_not_id_alone():
    defs = pd.DataFrame(dict(day=pd.to_datetime(["2013-06-03", "2013-06-04"]), instrument_id=[7, 8],
                             raw_symbol=["SPY   130720P00160000", "SPY   130720P00161000"],
                             multiplier_source="assumed_standard_root"))
    # id 7 on 06-04 belongs to another underlying (not in SPY defs that day) and must be dropped
    rows = pd.DataFrame(dict(day=pd.to_datetime(["2013-06-03", "2013-06-04", "2013-06-04"]), instrument_id=[7, 7, 8],
                             close=[1.0, 50.0, 2.0]))
    out, bad = map_rows(rows, defs)
    assert bad == 1
    assert list(out["symbol"]) == ["SPY   130720P00160000", "SPY   130720P00161000"]
    assert list(out["close"]) == [1.0, 2.0]
