"""Raw OPRA ohlcv-1d + definitions + statistics (verified, read only) -> Mode A daily-bar chain store.

    python tools/build_databento_bar_store.py --raw /home/claude/dbraw --periods 20130401-20130430 ... \
        --out store_db_bars --market store/market
Per-period mapped subsets are cached in <raw>/cache (reused, never re-decoded)."""
import argparse, glob, json, time, resource
from pathlib import Path
import pandas as pd
from optbt.data.adapters import databento_bars as dbb
from optbt.data.adapters.databento_bar_store import BandCosts, bar_chain, write_store

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True); ap.add_argument("--periods", nargs="+", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--market-dir", default="store/market")
ap.add_argument("--no-oi", action="store_true")
ap.add_argument("--max-dte", type=int, default=None, help="drop bars further than this from expiry (calendar days)")
ap.add_argument("--root", default="SPY"); ap.add_argument("--half-frac", type=float, default=0.05)
ap.add_argument("--min-half", type=float, default=0.01)
a = ap.parse_args()
cache = Path(a.raw) / "cache"; cache.mkdir(exist_ok=True)
rep = {}
def load(per):
    fb, fo = cache / f"bars_{per}.{a.root}.parquet", cache / f"oi_{per}.{a.root}.parquet"
    t = time.time()
    if not fb.exists() or (not a.no_oi and not fo.exists()):
        defs = dbb.read_definitions(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.definition.*.dbn.zst")), a.root)
        b, r = dbb.read_bars(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.ohlcv-1d.*.dbn.zst")), defs)
        b.to_parquet(fb); r["cached"] = False
        if not a.no_oi:
            dbb.read_open_interest(sorted(glob.glob(f"{a.raw}/opra-pillar-{per}.statistics.*.dbn.zst")), defs).to_parquet(fo)
    b = pd.read_parquet(fb, columns=["ts_event", "symbol", "publisher_id", "close", "volume"])
    if a.max_dte is not None:
        exp = pd.to_datetime("20" + b["symbol"].str[6:12], format="%Y%m%d")
        b = b[(exp - b["ts_event"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()).dt.days <= a.max_dte]
    o = None if a.no_oi else pd.read_parquet(fo)
    rep[per] = dict(rows=len(b), seconds=round(time.time() - t, 1))
    return b, o

md = Path(a.market_dir)
spot = pd.read_parquet(md / "spy_close.parquet")["close"].astype(float); spot.index = pd.to_datetime(spot.index)
irx = pd.read_parquet(md / "irx.parquet")["irx"].astype(float) / 100.0; irx.index = pd.to_datetime(irx.index)
dv = pd.read_parquet(md / "spy_div.parquet")["div"].astype(float); dv.index = pd.to_datetime(dv.index)
rate = lambda d: float(irx.asof(pd.Timestamp(d)))
qyield = lambda d: float(dv[(dv.index > pd.Timestamp(d) - pd.Timedelta(365, "D")) & (dv.index <= pd.Timestamp(d))].sum()
                         / spot.asof(pd.Timestamp(d)))
costs = BandCosts(a.half_frac, a.min_half)
pers = sorted(a.periods)
mans = []
for y in sorted({int(p[:4]) for p in pers}):  # one year at a time (bounded memory), carrying the prior period for greeks
    mine = [p for p in pers if int(p[:4]) == y]
    prev = [p for p in pers if int(p[:4]) < y][-1:]
    parts = [load(p) for p in prev + mine]
    B = pd.concat([b for b, _ in parts], ignore_index=True)
    O = None if a.no_oi else pd.concat([o for _, o in parts], ignore_index=True)
    ch = bar_chain(B, spot, rate, qyield, costs, root=a.root, oi=O)
    ch = ch[ch["ts"].dt.year == y]
    mans += write_store(ch, a.out, a.market_dir, costs,
                        source=dict(catalog="Meridium OPRA07 access kit", periods=mine, max_dte=a.max_dte), underlying=a.root)
    print(y, len(ch), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), "GB", flush=True)
    del B, O, parts, ch
print(json.dumps(dict(periods=rep, manifests=mans), indent=1, default=str))
