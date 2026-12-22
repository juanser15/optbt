"""In-memory chain store: per-day selection slices and cached, cleaned per-contract series."""
from __future__ import annotations

import os

from dataclasses import dataclass, fields
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from optbt.data.clean import CLEAN_VERSION, clean_contract
from optbt.data.manifest import data_version, read_manifests

PICK_MAX_REL_SPREAD, PICK_MAX_ABS_SPREAD = 0.9, 0.20


def chain_files(part: Path) -> list[str]:
    """Parquet sources of one clock: year partitions when the clock is compacted, else the per-day staged files
    (the 1m clock is only ever stored per day)."""
    part = Path(part)
    if any(part.glob("year=*/part.parquet")):
        return [f"{part}/*/part.parquet"]
    if any((part / "_days").glob("date=*.parquet")):
        return [f"{part}/_days/date=*.parquet"]
    raise FileNotFoundError(f"no chain partitions under {part}")


def _good_friday(y: int) -> pd.Timestamp:
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return pd.Timestamp(y, month, day + 1) - pd.Timedelta(2, "D")


def _friday_holiday(d: pd.Timestamp) -> bool:
    """US exchange holidays that can fall on a third Friday: Good Friday, and Juneteenth (from 2022, observed on
    Friday when June 19 is a Saturday)."""
    if d == _good_friday(d.year):
        return True
    if d.year >= 2022 and d.month == 6:
        j = pd.Timestamp(d.year, 6, 19)
        return d == (j - pd.Timedelta(1, "D") if j.weekday() == 5 else j)
    return False


def is_monthly(expiry: str) -> bool:
    """Standard monthly expiry: the third Friday of the month, the Saturday after it (pre-2015 convention), or the
    Thursday before it when that Friday is an exchange holiday (Good Friday, Juneteenth)."""
    d = pd.Timestamp(expiry)
    first = d.replace(day=1)
    third_fri = first + pd.Timedelta((4 - first.weekday()) % 7 + 14, "D")
    return (d == third_fri or d == third_fri + pd.Timedelta(1, "D")
            or (d == third_fri - pd.Timedelta(1, "D") and _friday_holiday(third_fri)))


@dataclass
class ContractSeries:
    """Cleaned series of one contract on the clock calendar; idx are contiguous calendar positions."""
    idx: np.ndarray
    mid: np.ndarray
    spr: np.ndarray
    iv: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    bid: np.ndarray
    stub: np.ndarray
    stale_days: np.ndarray

    def at(self, i: int) -> int:
        """array position for calendar position i, or -1 if outside the series window"""
        k = i - int(self.idx[0]) if len(self.idx) else -1
        return k if 0 <= k < len(self.idx) else -1


class ChainStore:
    """Loads one clock of one underlying into numpy arrays.

    Rows with ask <= 0 (no quote) are excluded, as in the studies. Keys and crossed quotes are validated on load.
    pick(): among the day's rows on (expiry, type) with bid > 0, delta != 0 and (spr/mid < 0.9 or spr < 0.20),
    the strike whose vendor delta is closest to the target; ties go to the lower strike.
    """

    def __init__(self, root: str, clock: str = "daily", cache_dir: str | None = None, underlying: str = "SPY",
                 years: tuple[int, ...] | None = None, max_dte: int | None = None):
        """years: load only these year partitions; max_dte: drop rows more than max_dte calendar days from expiry.
        Both are pushed down to the parquet scan (the clean 'all' clock is too large to load whole). A contract's
        cleaning restarts at the window start."""
        self.root, self.clock, self.underlying = str(root), clock, underlying
        part = Path(root) / f"underlying={underlying}" / f"clock={clock}"
        man = read_manifests(part)
        self.years, self.max_dte = (tuple(sorted(years)) if years else None), max_dte
        if self.years:
            man = [m for m in man if m["year"] in self.years]
            if not man:
                raise ValueError(f"no partitions for years {self.years} under {part}")
        # Mode A (trade-bar) stores carry greeks from the prior session; quote stores carry same-snapshot greeks
        self.execution_mode = (man[0].get("execution_mode", "C_quotes") if man else "C_quotes")
        self.data_version = data_version(man + ([{"filter": {"years": self.years, "max_dte": max_dte}}]
                                                if (self.years or max_dte) else []))
        self.cache_dir = cache_dir
        self.cache_hits = 0
        self.cache_root = Path(cache_dir) / f"{self.data_version}-{CLEAN_VERSION}" if cache_dir else None
        df = self._load(part)
        ts = df.pop("ts")
        self.calendar = pd.DatetimeIndex(np.unique(ts), name="ts")
        self._ts_i = np.searchsorted(self.calendar.values, ts).astype(np.int32)
        del ts
        days, exp_i = np.unique(df.pop("exp_d"), return_inverse=True)
        self._exp_codes = np.array([str(d) for d in days.astype("datetime64[D]")], dtype=object)  # ISO sorts as dates do
        self._exp_i = exp_i.astype(np.int32)
        del exp_i
        self._type = df.pop("is_call").astype(np.int8)  # 1 call, 0 put
        for c in ("strike", "bid", "ask", "iv", "delta", "gamma", "vega", "theta"):
            setattr(self, "_" + c, df.pop(c))
        self._validate()
        # per-day selection groups: rows are sorted by (ts, expiry, type, strike)
        key = (self._ts_i.astype(np.int64) * len(self._exp_codes) + self._exp_i) * 2 + self._type
        brk = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
        self._grp = {int(key[s]): (int(s), int(e)) for s, e in zip(brk[:-1], brk[1:])}
        # per-day expiries
        dk = self._ts_i.astype(np.int64) * len(self._exp_codes) + self._exp_i
        u = np.unique(dk)
        self._day_exps: dict[int, list[str]] = {}
        for t, e in zip(u // len(self._exp_codes), u % len(self._exp_codes)):
            self._day_exps.setdefault(int(t), []).append(str(self._exp_codes[e]))
        # per-contract rows
        self._ck = np.lexsort((self._ts_i, self._strike, self._type, self._exp_i)).astype(np.int32)
        ce, ct, cs = self._exp_i[self._ck], self._type[self._ck], self._strike[self._ck]
        chg = (ce[1:] != ce[:-1]) | (ct[1:] != ct[:-1]) | (cs[1:] != cs[:-1])
        cb = np.flatnonzero(np.r_[True, chg, True])
        self._contract = {(str(self._exp_codes[ce[s]]), "C" if ct[s] else "P", float(cs[s])): (int(s), int(e))
                          for s, e in zip(cb[:-1], cb[1:])}
        self._series: dict[tuple, ContractSeries | None] = {}

    def _load(self, part: Path) -> dict[str, np.ndarray]:
        """Columns as plain arrays, one year file at a time (expiry as days since 1970): a 14-year SPY chain loads in a
        fraction of the memory a single sorted query over all files needs."""
        c = duckdb.connect()
        c.execute("SET enable_progress_bar=false")
        c.execute("SET memory_limit='1500MB'")
        files = ([str(part / f"year={y}" / "part.parquet") for y in self.years] if self.years
                 else chain_files(part))
        dte = (f" AND date_diff('day', CAST(ts AS DATE), CAST(expiry AS DATE)) <= {int(self.max_dte)}"
               if self.max_dte is not None else "")
        num = ("strike", "bid", "ask", "iv", "delta", "gamma", "vega", "theta")
        cols = ", ".join(f"CAST({x} AS DOUBLE) AS {x}" for x in num)
        parts: dict[str, list] = {}
        for f in sorted(files, key=str):
            r = c.execute(f"""SELECT ts, CAST(date_diff('day', DATE '1970-01-01', CAST(expiry AS DATE)) AS INTEGER) AS exp_d,
                CAST(type = 'C' AS TINYINT) AS is_call, {cols}
                FROM read_parquet('{f}') WHERE ask > 0{dte} ORDER BY ts, expiry, type, strike""").fetchnumpy()
            if not len(r["ts"]):
                continue
            for k, v in r.items():
                if isinstance(v, np.ma.MaskedArray):   # SQL NULL
                    v = v.filled(np.nan) if v.dtype.kind == "f" else np.asarray(v)
                parts.setdefault(k, []).append(v)
        c.close()
        if not parts:
            raise ValueError(f"no quotes in {part}")
        out = {}
        for k in list(parts):
            out[k] = np.concatenate(parts.pop(k))
        if (np.diff(out["ts"]) < np.timedelta64(0)).any():
            raise ValueError("year partitions overlap in time")
        return out

    def _validate(self) -> None:
        bad = self._bid > self._ask
        if bad.any():
            raise ValueError(f"crossed quotes in store: {int(bad.sum())} rows")
        same = ((self._ts_i[1:] == self._ts_i[:-1]) & (self._exp_i[1:] == self._exp_i[:-1])
                & (self._type[1:] == self._type[:-1]) & (self._strike[1:] == self._strike[:-1]))
        if same.any():
            raise ValueError(f"duplicate keys in store: {int(same.sum())} rows")

    # ---- calendar / tenor -------------------------------------------------------------------------------------
    def ts_index(self, ts) -> int:
        """calendar position of ts, or -1 if ts is not a snapshot"""
        i = int(np.searchsorted(self.calendar.values, np.datetime64(pd.Timestamp(ts))))
        return i if i < len(self.calendar) and self.calendar[i] == pd.Timestamp(ts) else -1

    def expiries(self, ts) -> list[str]:
        return list(self._day_exps.get(self.ts_index(ts), []))

    def nearest_expiry(self, ts, min_dte: int) -> str | None:
        """nearest listed expiry with >= min_dte calendar days (whatever the store lists: weeklies, quarter-ends...)"""
        d = pd.Timestamp(ts).normalize()
        ok = [e for e in self.expiries(ts) if (pd.Timestamp(e) - d).days >= min_dte]
        return ok[0] if ok else None

    def nearest_monthly(self, ts, min_dte: int) -> str | None:
        """nearest standard monthly expiry (third Friday / following Saturday) with >= min_dte calendar days"""
        d = pd.Timestamp(ts).normalize()
        ok = [e for e in self.expiries(ts) if is_monthly(e) and (pd.Timestamp(e) - d).days >= min_dte]
        return ok[0] if ok else None

    def target_dte(self, ts, dte: int, candidates: list[str]) -> str | None:
        d = pd.Timestamp(ts).normalize()
        return min(candidates, key=lambda e: abs((pd.Timestamp(e) - d).days - dte)) if candidates else None

    # ---- selection --------------------------------------------------------------------------------------------
    def _slice(self, ts, expiry: str, type: str) -> tuple[int, int] | None:
        i = self.ts_index(ts)
        e = int(np.searchsorted(self._exp_codes, expiry))
        if i < 0 or e >= len(self._exp_codes) or self._exp_codes[e] != expiry:
            return None
        return self._grp.get((i * len(self._exp_codes) + e) * 2 + (1 if type == "C" else 0))

    def _eligible(self, s: int, e: int, need_delta: bool = True) -> np.ndarray:
        """two-sided, not too wide; delta picks also need a usable vendor delta (some days carry none)"""
        bid, ask, dl = self._bid[s:e], self._ask[s:e], self._delta[s:e]
        mid, spr = (bid + ask) / 2.0, ask - bid
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = (bid > 0) & ((spr / mid < PICK_MAX_REL_SPREAD) | (spr < PICK_MAX_ABS_SPREAD))
        return ok & np.isfinite(dl) & (dl != 0) if need_delta else ok

    def pick(self, ts, expiry: str, type: str, delta: float, with_delta: bool = False):
        """Strike whose delta is nearest the target among eligible rows (nearest available, never interpolated).
        with_delta=True returns (strike, delta actually hit) so callers can log the miss."""
        none = (None, None) if with_delta else None
        sl = self._slice(ts, expiry, type)
        if sl is None:
            return none
        s, e = sl
        ok = self._eligible(s, e)
        if not ok.any():
            return none
        j = s + int(np.argmin(np.where(ok, np.abs(self._delta[s:e] - delta), np.inf)))
        return (float(self._strike[j]), float(self._delta[j])) if with_delta else float(self._strike[j])

    def pick_gamma(self, ts, expiry: str, type: str, gamma: float, spot: float) -> float | None:
        """Out-of-the-money strike (calls above spot, puts below) whose vendor gamma is nearest `gamma`."""
        sl = self._slice(ts, expiry, type)
        if sl is None or not np.isfinite(spot) or not np.isfinite(gamma):
            return None
        s, e = sl
        K = self._strike[s:e]
        ok = self._eligible(s, e) & np.isfinite(self._gamma[s:e]) & ((K > spot) if type == "C" else (K < spot))
        if not ok.any():
            return None
        return float(K[int(np.argmin(np.where(ok, np.abs(self._gamma[s:e] - gamma), np.inf)))])

    def pick_own_delta(self, ts, expiry: str, type: str, delta: float, spot: float, r: float, q: float) -> float | None:
        """Delta pick from own Black-Scholes delta at the IV implied by each mid quote (for days whose vendor
        greeks are missing). T counts to 16:00 on expiry, in years of 365 days."""
        from optbt.pricing.bs import bs_greeks, implied_vol
        if self.execution_mode == "A_daily_trade_bar":
            return None  # the mid here is bar n, the execution bar: deltas from it would be same-bar information
        sl = self._slice(ts, expiry, type)
        if sl is None or not np.isfinite(spot):
            return None
        s, e = sl
        ok = self._eligible(s, e, need_delta=False)
        if not ok.any():
            return None
        K = self._strike[s:e][ok]
        mid = (self._bid[s:e][ok] + self._ask[s:e][ok]) / 2.0
        T = (pd.Timestamp(expiry) + pd.Timedelta(16, "h") - pd.Timestamp(ts)).total_seconds() / (365 * 86400)
        iv = implied_vol(mid, spot, K, T, r, q, type)
        dl = bs_greeks(spot, K, T, iv, r, q, type)["delta"]
        fin = np.isfinite(iv)
        if not fin.any():
            return None
        return float(K[np.argmin(np.where(fin, np.abs(dl - delta), np.inf))])

    def pick_moneyness(self, ts, expiry: str, type: str, k_over_s: float, spot: float) -> float | None:
        if not np.isfinite(spot) or spot <= 0:
            return None
        sl = self._slice(ts, expiry, type)
        if sl is None:
            return None
        s, e = sl
        ok = self._eligible(s, e, need_delta=False)
        if not ok.any():
            return None
        dist = np.where(ok, np.abs(self._strike[s:e] / spot - k_over_s), np.inf)
        return float(self._strike[s + int(np.argmin(dist))])

    def quotes(self, ts, expiry: str, type: str) -> pd.DataFrame | None:
        """raw quotes of one (snapshot, expiry, type), indexed by strike"""
        sl = self._slice(ts, expiry, type)
        if sl is None:
            return None
        s, e = sl
        return pd.DataFrame({"bid": self._bid[s:e], "ask": self._ask[s:e], "delta": self._delta[s:e]},
                            index=pd.Index(self._strike[s:e], name="strike"))

    # ---- series -----------------------------------------------------------------------------------------------
    def series(self, expiry: str, type: str, strike: float) -> ContractSeries | None:
        key = (expiry, type, float(strike))
        if key in self._series:
            return self._series[key]
        path = None
        if self.cache_root is not None:
            path = self.cache_root / f"{expiry}_{type}_{strike:g}.npz"
            if path.exists():
                with np.load(path) as z:
                    cs = ContractSeries(**{f.name: z[f.name] for f in fields(ContractSeries)})
                self.cache_hits += 1
                self._series[key] = cs
                return cs
        cs = self._build(key)
        if cs is not None and path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
            try:  # atomic: a reader sees the old state or the whole file, never a partial one
                with open(tmp, "wb") as f:
                    np.savez(f, **{f_.name: getattr(cs, f_.name) for f_ in fields(ContractSeries)})
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        self._series[key] = cs
        return cs

    def _build(self, key: tuple) -> ContractSeries | None:
        se = self._contract.get(key)
        if se is None:
            return None
        r = self._ck[se[0]:se[1]]
        df = pd.DataFrame({"ts": self.calendar.values[self._ts_i[r]], "expiry": key[0], "bid": self._bid[r],
                           "ask": self._ask[r], "iv": self._iv[r], "delta": self._delta[r], "gamma": self._gamma[r],
                           "vega": self._vega[r], "theta": self._theta[r]})
        out = clean_contract(df, self.calendar)
        idx = np.searchsorted(self.calendar.values, out.index.values).astype(np.int32)
        return ContractSeries(idx=idx, **{c: out[c].to_numpy(dtype=np.float64) for c in
                                          ("mid", "spr", "iv", "delta", "gamma", "vega", "theta", "bid")},
                              stub=out["stub"].to_numpy(dtype=bool), stale_days=out["stale_days"].to_numpy(np.int32))
