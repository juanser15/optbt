"""Multi-asset daily option panel for the signals / relative-value engine.

Source: the monthly OPRA ohlcv-1d builds (tools/build_eq_month.py -> month/bars_YYYY-MM.parquet) and parity forwards
(tools/build_eq_forwards.py -> prep/fwd_YYYY-MM.parquet). Raw files are read only; one cached panel per root is written
to <base>/cache/panel_<ROOT>.parquet and rebuilt when the source file list changes.

Conventions
- price: `ref` = median venue close of the day's trades (no quotes before 2026). Rows without a trade that day are absent.
- F: parity forward of that expiry (gate pairs >= 3 and mad_rel <= 0.5%); expiries without one use the nearest
  gated expiry's forward that day (carry ignored).
- spot: forward of the nearest gated expiry with at least 2 trading days left (a spot proxy; carry ignored, a few bp).
- td: NYSE trading days to expiry; T = td / 252 (trading-day time). iv, delta, gamma, vega: Black-76 (BSM with S = F,
  r = q = rate). vega per 1.00 of vol, per share.
- spot: the official close where <market>/<ROOT>.csv exists (SPX.csv for SPXW) and agrees with the forwards; else the proxy.
- div: cash dividend per share going ex that day (0 without a market file): the stock hedge pays or receives it.
- split: |ln spot move| > 0.25 AND the chain was relisted on new strikes; the engine flattens that root there. A crash is
  not a split.
"""
from __future__ import annotations

import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from optbt.pricing.bs import bs_greeks, implied_vol

HOLIDAYS = [  # NYSE full-day closures 2013-2026
    "2013-01-01", "2013-01-21", "2013-02-18", "2013-03-29", "2013-05-27", "2013-07-04", "2013-09-02", "2013-11-28",
    "2013-12-25", "2014-01-01", "2014-01-20", "2014-02-17", "2014-04-18", "2014-05-26", "2014-07-04", "2014-09-01",
    "2014-11-27", "2014-12-25", "2015-01-01", "2015-01-19", "2015-02-16", "2015-04-03", "2015-05-25", "2015-07-03",
    "2015-09-07", "2015-11-26", "2015-12-25", "2016-01-01", "2016-01-18", "2016-02-15", "2016-03-25", "2016-05-30",
    "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-26", "2017-01-02", "2017-01-16", "2017-02-20", "2017-04-14",
    "2017-05-29", "2017-07-04", "2017-09-04", "2017-11-23", "2017-12-25", "2018-01-01", "2018-01-15", "2018-02-19",
    "2018-03-30", "2018-05-28", "2018-07-04", "2018-09-03", "2018-11-22", "2018-12-05", "2018-12-25", "2019-01-01",
    "2019-01-21", "2019-02-18", "2019-04-19", "2019-05-27", "2019-07-04", "2019-09-02", "2019-11-28", "2019-12-25",
    "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07", "2020-11-26",
    "2020-12-25", "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05", "2021-09-06",
    "2021-11-25", "2021-12-24", "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20", "2022-07-04",
    "2022-09-05", "2022-11-24", "2022-12-26", "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07", "2023-05-29",
    "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15", "2024-02-19",
    "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25", "2025-01-01",
    "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19",
    "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"]
_HOL = np.array(HOLIDAYS, dtype="datetime64[D]")
SPLIT_JUMP = 0.25      # |ln spot move| that triggers the relisting check
SPLIT_OVERLAP = 0.40   # below this share of surviving contracts the move is a split


def trading_days(day, expiry) -> np.ndarray:
    """NYSE trading days from day (exclusive) to expiry (inclusive); Saturday expiries count as the Friday."""
    d = np.asarray(pd.to_datetime(day).values.astype("datetime64[D]"))
    e = np.asarray(pd.to_datetime(expiry).values.astype("datetime64[D]"))
    sat = (e.astype("datetime64[D]").view("int64") - 2) % 7 == 0  # 1970-01-03 was a Saturday
    e = np.where(sat, e - np.timedelta64(1, "D"), e)
    return np.busday_count(d + np.timedelta64(1, "D"), e + np.timedelta64(1, "D"), holidays=_HOL)


def sync_itm_forward(b: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Every OTM row (against F) that traded prices its ITM partner at the same strike: C - P = exp(-rT) (F - K), floored at
    intrinsic vs spot; the partner row is added when it did not trade itself (volume 0). ITM rows without a traded partner
    keep their own trade, floored at intrinsic. A daily bar's own ITM price can be hours stale; see optbt.data.sync."""
    k = ["day", "expiry", "strike"]
    otm = np.where(b["type"] == "C", b.strike >= b.F, b.strike < b.F)
    o = b[otm].assign(price_src="trade")
    p = o.copy()
    p["type"] = np.where(o["type"] == "C", "P", "C")
    sg = np.where(p["type"] == "C", 1.0, -1.0)
    px = p.ref + sg * np.exp(-rate * p.td / 252.0) * (p.F - p.strike)
    p["ref"] = np.maximum(np.maximum(px, sg * (p.spot - p.strike)), 0.01)
    p["price_src"] = "parity"
    own = b.loc[~otm, k + ["type", "volume"]]
    p = p.drop(columns="volume").merge(own, on=k + ["type"], how="left", validate="one_to_one")
    p["volume"] = p.volume.fillna(0).astype("int64")
    q = b[~otm].merge(p[k + ["type"]].assign(_h=True), on=k + ["type"], how="left", validate="one_to_one")
    q = q[q["_h"].isna()].drop(columns="_h")
    intr = np.where(q["type"] == "C", q.spot - q.strike, q.strike - q.spot)
    q["price_src"] = np.where(q.ref < intr, "intrinsic_floor", "trade_itm")
    q["ref"] = np.maximum(q.ref, intr)
    return pd.concat([o, p[o.columns], q[o.columns]], ignore_index=True)


def is_relisting(prev: set, now: set) -> bool:
    """A split relists the chain on new strikes: almost none of yesterday's (expiry, type, strike) trade today (0-8% on
    2015-2024 splits). In a real crash they still do (76-97%: NFLX 2022-04-20, META 2022-10-27, IWM 2020-03-16)."""
    return len(prev) > 0 and len(prev & now) / len(prev) < SPLIT_OVERLAP


class MultiStore:
    """Per-root daily panels built from the monthly OPRA bars and forwards under `base` (base/month, base/prep)."""

    def __init__(self, base: str, rate: float = 0.0, month_dir: str = "month2", prep_dir: str = "prep2",
                 market: str | None = None, max_td: int = 260, max_logm: float = 0.6):
        self.base = Path(base)
        self.rate, self.max_td, self.max_logm = float(rate), int(max_td), float(max_logm)
        self.bars = sorted(glob.glob(str(self.base / month_dir / "bars_*.parquet")))
        self.fwds = sorted(glob.glob(str(self.base / prep_dir / "fwd_*.parquet")))
        if not self.bars or not self.fwds:
            raise FileNotFoundError(f"no {month_dir}/bars_*.parquet or {prep_dir}/fwd_*.parquet under {self.base}")
        self.market = Path(market) if market else None
        self.cache = self.base / "cache"
        self.cache.mkdir(exist_ok=True)
        self._mem: dict[tuple, pd.DataFrame] = {}

    # ---- discovery -------------------------------------------------------------------------------------------
    def coverage(self) -> dict:
        m = lambda p: Path(p).stem.split("_")[1]
        return dict(first=m(self.bars[0]), last=m(self.bars[-1]), months=len(self.bars))

    def roots(self, top: int = 300) -> list[str]:
        """Roots ranked by total option volume in the last 12 built months (cached)."""
        p = self.cache / "roots.json"
        key = self._key("roots")
        if p.exists():
            j = json.loads(p.read_text())
            if j.get("key") == key:
                return j["roots"][:top]
        t = ds.dataset(self.bars[-12:], format="parquet").to_table(columns=["root", "volume"]).to_pandas()
        r = t.groupby("root").volume.sum().sort_values(ascending=False).index.tolist()
        p.write_text(json.dumps(dict(key=key, roots=r)))
        return r[:top]

    def _key(self, tag: str) -> str:
        h = hashlib.sha256((tag + "|" + "|".join(Path(f).name + str(Path(f).stat().st_size) for f in
                                                  self.bars + self.fwds) + f"|v3|{self.market}|{self.rate}|{self.max_td}|{self.max_logm}").encode())
        return h.hexdigest()[:16]

    # ---- panel -----------------------------------------------------------------------------------------------
    def panel(self, root: str, max_td: int | None = None) -> pd.DataFrame:
        """The root's daily panel, up to max_td trading days to expiry (None = everything built)."""
        k = (root, max_td)
        if k in self._mem:
            return self._mem[k]
        p = self.cache / f"panel_{root}.parquet"
        meta = self.cache / f"panel_{root}.json"
        key = self._key(root)
        if not (p.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key):
            self._write(root, p, meta, key)
        cols = ["day", "root", "expiry", "type", "strike", "ref", "F", "spot", "div", "td", "T", "iv", "delta", "gamma",
                "vega", "volume", "split"]
        df = pd.read_parquet(p, columns=cols, filters=None if max_td is None else [("td", "<=", int(max_td))])
        df["root"], df["type"] = df.root.astype("category"), df["type"].astype("category")
        for q in [q for q in self._mem if q[0] == root]:   # one version per root in memory
            del self._mem[q]
        self._mem[k] = df
        return df

    def release(self, keep: list[str]) -> None:
        """Forget panels of other roots: a full history of two large roots does not fit next to a third."""
        for q in [q for q in self._mem if q[0] not in keep]:
            del self._mem[q]

    def _write(self, root: str, p: Path, meta: Path, key: str) -> None:
        """Build one calendar year at a time, then flag spot jumps on the whole series."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        years = sorted({Path(f).stem.split("_")[1][:4] for f in self.bars})
        parts, spot, keys, splits, last = [], [], ["expiry", "type", "strike"], set(), None
        for y in years:
            b = [f for f in self.bars if Path(f).stem.split("_")[1][:4] == y]
            w = [f for f in self.fwds if Path(f).stem.split("_")[1][:4] == y]
            d = self._build(root, b, w) if w else None
            if d is not None and len(d):
                sp = d.groupby("day").spot.first()
                whole = sp if last is None else pd.concat([pd.Series({last[0]: last[1]}), sp])
                key_set = lambda t: set(map(tuple, d.loc[(d.day == t) & (d.volume > 0), keys].itertuples(index=False)))
                for t in whole.index[np.log(whole).diff().abs() > SPLIT_JUMP]:
                    t0 = whole.index[whole.index.get_loc(t) - 1]
                    before = last[2] if last is not None and t0 == last[0] else key_set(t0)
                    if is_relisting({x for x in before if x[0] > t}, key_set(t)):
                        splits.add(t)
                last = (sp.index[-1], float(sp.iloc[-1]), key_set(sp.index[-1]))
                spot.append(sp)
                t = self.cache / f".{root}_{y}.parquet"
                d.to_parquet(t, index=False)
                parts.append(t)
        if not parts:
            raise KeyError(f"root {root!r} not in the OPRA bars")
        sp = pd.concat(spot).sort_index()
        tmp, wr, n = p.with_suffix(".tmp"), None, 0
        for t in parts:
            d = pd.read_parquet(t)
            d["split"] = d.day.isin(splits)
            tb = pa.Table.from_pandas(d, preserve_index=False)
            wr = wr or pq.ParquetWriter(tmp, tb.schema)
            wr.write_table(tb.cast(wr.schema))
            n += len(d)
        wr.close()
        for t in parts:
            t.unlink()
        tmp.rename(p)
        meta.write_text(json.dumps(dict(key=key, root=root, rows=n, first=str(sp.index[0])[:10], last=str(sp.index[-1])[:10])))

    def official(self, root: str) -> pd.DataFrame | None:
        f = self.market / f"{'SPXD' if root in ('SPX', 'SPXW') else root}.csv" if self.market else None
        return pd.read_csv(f, parse_dates=["Date"]).set_index("Date") if f is not None and f.exists() else None

    def _build(self, root: str, bars: list, fwds: list) -> pd.DataFrame | None:
        f = ds.field("root") == root
        b = ds.dataset(bars, format="parquet").to_table(
            filter=f, columns=["day", "root", "expiry", "type", "strike", "ref", "volume"]).to_pandas()
        if b.empty:
            return None
        fw = ds.dataset(fwds, format="parquet").to_table(filter=f).to_pandas()
        for d in (b, fw):
            d["day"] = pd.to_datetime(d["day"]).astype("datetime64[ns]")
            d["expiry"] = pd.to_datetime(d["expiry"]).astype("datetime64[ns]")
        fw = fw[(fw.pairs >= 3) & (fw.mad_rel <= 0.005)].copy()
        fw["td"] = trading_days(fw.day, fw.expiry)
        # spot proxy: nearest gated expiry with td >= 2
        sp = fw[fw.td >= 2].sort_values(["day", "td"]).groupby("day").head(1).set_index("day").F.rename("spot")
        sp = sp.sort_index()
        b = b.merge(fw[["day", "expiry", "F"]], on=["day", "expiry"], how="left", validate="many_to_one")
        miss = b.F.isna()
        if miss.any():  # nearest gated expiry's forward that day
            near = fw[["day", "expiry", "F"]].rename(columns={"expiry": "e2", "F": "F2"})
            m = b.loc[miss, ["day", "expiry"]].reset_index().merge(near, on="day", how="inner")
            m["gap"] = (m.expiry - m.e2).abs()
            m = m.sort_values("gap").groupby("index").head(1).set_index("index")
            b.loc[m.index, "F"] = m.F2
        b = b.merge(sp.reset_index(), on="day", how="left", validate="many_to_one")
        b = b.dropna(subset=["F", "spot"])
        b["div"] = 0.0
        off = self.official(root)
        if off is not None:
            m = b.day.map(off.Close)
            good = (m / b.spot - 1).abs().groupby(b.day).transform("first") < 0.08   # proxy and close must agree
            b["spot"] = np.where(m.notna() & good, m, b.spot)
            b["div"] = b.day.map(off.Dividends).fillna(0.0)
        b["td"] = trading_days(b.day, b.expiry)
        b = b[(b.td >= 1) & (b.td <= self.max_td) & (b.ref > 0)]
        b = b[np.abs(np.log(b.strike / b.F)) <= self.max_logm].copy()
        b = sync_itm_forward(b, self.rate)
        T = b.td.to_numpy() / 252.0
        r = self.rate
        F, K, typ, px = b.F.to_numpy(), b.strike.to_numpy(), b["type"].to_numpy(), b.ref.to_numpy().astype(float)
        iv = implied_vol(px, F, K, T, r, r, typ)
        g = bs_greeks(F, K, T, np.nan_to_num(iv, nan=0.3), r, r, typ)
        b["T"], b["iv"] = T, iv
        for k in ("delta", "gamma", "vega"):
            b[k] = np.where(np.isfinite(iv), g[k], np.nan)
        b["ref"] = b.ref.astype(float)
        for c in ("F", "spot", "div", "T", "iv", "delta", "gamma", "vega"):
            b[c] = b[c].astype("float32")
        b["td"] = b.td.astype("int16")
        return b.sort_values(["day", "expiry", "type", "strike"]).reset_index(drop=True)
