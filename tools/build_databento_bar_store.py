"""Raw OPRA ohlcv-1d + definitions + statistics (verified, read only) -> Mode A daily-bar chain store.

    python tools/build_databento_bar_store.py --raw /home/claude/dbraw --periods 20130401-20130430 ... \
        --out store_db_bars --market store/market
Per-period mapped subsets are cached in <raw>/cache (reused, never re-decoded)."""
import argparse, glob, json, time, resource
from pathlib import Path
import pandas as pd
from optbt.data.adapters import databento_bars as dbb
from optbt.data.adapters.databento_bar_store import BandCosts, bar_chain, write_store
from optbt.data.market import MarketData

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--periods", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--market-store", default="store")
ap.add_argument("--root", default="SPY"); ap.add_argument("--half-frac", type=float, default=0.05)
ap.add_argument("--min-half", type=float, default=0.01)
a = ap.parse_args()
cache = Path(a.raw) / "cache"; cache.mkdir(exist_ok=True)
bars, ois, rep = [], [], {}
for per in sorted(a.periods):
    fb, fo = cache / f"bars_{per}.{a.root}.parquet", cache / f"oi_{per}.{a.root}.parquet"
    t = time.time()
    if not (fb.exists() and fo.exists()):
        defs = dbb.read_definitions(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.definition.*.dbn.zst")), a.root)
        b, r = dbb.read_bars(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.ohlcv-1d.*.dbn.zst")), defs)
        o = dbb.read_open_interest(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.statistics.*.dbn.zst")), defs)
        b.to_parquet(fb); o.to_parquet(fo); r["cached"] = False
    else:
        r = {"cached": True}
    bars.append(pd.read_parquet(fb)); ois.append(pd.read_parquet(fo))
    r.update(seconds_total=round(time.time() - t, 1), rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    rep[per] = r; print(per, r, flush=True)
mk = MarketData(a.market_store, clock="daily", underlying=a.root)
spot = mk._close
costs = BandCosts(a.half_frac, a.min_half)
ch = bar_chain(pd.concat(bars, ignore_index=True), spot, mk.rate, mk.qyield, costs, root=a.root,
               oi=pd.concat(ois, ignore_index=True))
mans = write_store(ch, a.out, str(Path(a.market_store) / "market"), costs,
                   source=dict(catalog="Meridium OPRA07 access kit", periods=sorted(a.periods)), underlying=a.root)
print(json.dumps(dict(periods=rep, manifests=mans), indent=1, default=str))
