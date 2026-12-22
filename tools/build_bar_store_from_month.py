"""Monthly consolidated OPRA bars (tools/build_eq_month.py output) -> Mode A daily-bar chain store for one root,
the same format tools/build_databento_bar_store.py writes, so the Systematic tab runs on any optionable name.

    python tools/build_bar_store_from_month.py --base /home/claude/eqopt --root QQQ \
        --market-csv /home/claude/market_raw --out stores/QQQ [--spot-root SPX]

Market files (read only): <market-csv>/<ROOT>.csv (Date, Close, Dividends: unadjusted close and cash dividends, e.g.
from Yahoo) and IRX.csv (13-week T-bill, percent). They become store/market/{spy_close,spy_div,irx}.parquet (the
file names are the store format's; they hold this root's data)."""
import argparse
import glob
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from optbt.data.sync import sync_itm
from optbt.data.adapters.databento_bar_store import BandCosts, consolidated_chain, write_store

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--spot-root", help="market CSV name when it differs from the option root (SPXW -> SPX)")
ap.add_argument("--market-csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--month-dir", default="month2")
ap.add_argument("--european", action="store_true", help="cash-settled index root: no intrinsic floor")
ap.add_argument("--max-dte", type=int, default=400)
ap.add_argument("--half-frac", type=float, default=0.05)
ap.add_argument("--min-half", type=float, default=0.01)
a = ap.parse_args()

mc = Path(a.market_csv)
m = pd.read_csv(mc / f"{a.spot_root or a.root}.csv", parse_dates=["Date"]).set_index("Date")
irx = pd.read_csv(mc / "IRX.csv", parse_dates=["Date"]).set_index("Date")
mk = Path(a.out) / "market_src"
mk.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"close": m.Close.astype(float)}).to_parquet(mk / "spy_close.parquet")
dv = m.Dividends[m.Dividends > 0].astype(float)
pd.DataFrame({"div": dv}).to_parquet(mk / "spy_div.parquet")
pd.DataFrame({"irx": irx.Close.astype(float)}).to_parquet(mk / "irx.parquet")

spot = m.Close.astype(float)
r = irx.Close.astype(float) / 100.0
rate = lambda d: float(r.asof(pd.Timestamp(d)))
qyield = lambda d: float(dv[(dv.index > pd.Timestamp(d) - pd.Timedelta(365, "D")) & (dv.index <= pd.Timestamp(d))].sum()
                         / spot.asof(pd.Timestamp(d)))
files = sorted(glob.glob(f"{a.base}/{a.month_dir}/bars_*.parquet"))
costs = BandCosts(a.half_frac, a.min_half)
mans, prev = [], None
for y in sorted({Path(f).stem[5:9] for f in files}):
    fy = [f for f in files if Path(f).stem[5:9] == y]
    cb = ds.dataset(fy, format="parquet").to_table(filter=ds.field("root") == a.root).to_pandas()
    cb["day"] = pd.to_datetime(cb["day"]).astype("datetime64[ns]")
    cb["expiry"] = pd.to_datetime(cb["expiry"]).astype("datetime64[ns]")
    cb = cb[(cb.expiry - cb.day).dt.days <= a.max_dte]
    cb = sync_itm(cb, spot, rate, dv, european=a.european)
    both = cb if prev is None else pd.concat([prev, cb], ignore_index=True)
    ch = consolidated_chain(both, spot, rate, qyield, costs, root=a.root)
    ch = ch[ch["ts"].dt.year == int(y)]
    ch["underlying"] = a.root
    mans += write_store(ch, a.out, str(mk), costs, underlying=a.root,
                        source=dict(catalog="Meridium OPRA07 access kit (ohlcv-1d, consolidated monthly bars)",
                                    year=int(y), max_dte=a.max_dte, market="Yahoo close/dividends, ^IRX"))
    last_day = cb.day.max()
    prev = cb[cb.day == last_day]
    print(y, len(ch), flush=True)
