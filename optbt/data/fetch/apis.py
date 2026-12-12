"""Small HTTP clients for Twelve Data (bars, dividends) and FRED (series). Keys come from the caller (Replit
Secrets); they are sent as query parameters and never written to outputs or logs."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TD_URL = "https://api.twelvedata.com"
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


class ApiError(RuntimeError):
    pass


def http_get_json(url: str, params: dict, retries: int = 3, timeout: float = 60.0) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(retries):
        try:
            with urllib.request.urlopen(q, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and i < retries - 1:
                time.sleep(8 * (i + 1))
                continue
            raise ApiError(f"{url}: HTTP {e.code}") from None
    raise ApiError(f"{url}: no response")


def _chunks(start, end, days: int):
    a, b = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    while a <= b:
        e = min(a + pd.Timedelta(days=days - 1), b)
        yield a, e
        a = e + pd.Timedelta(days=1)


def _td_check(j: dict) -> list:
    if j.get("status") == "error":
        msg = str(j.get("message", ""))
        if "no data" in msg.lower():
            return []
        raise ApiError(f"Twelve Data: {msg}")
    return j.get("values", [])


def twelve_data_bars(symbol: str, start, end, interval: str, apikey: str, out: str, http_get=None,
                     days_per_call: int | None = None) -> str:
    """Bars in America/New_York, label = bar start, ascending, unique. Written to out (CSV)."""
    get = http_get or http_get_json
    days_per_call = days_per_call or (10 if interval.endswith("min") else 3000)
    rows = []
    for a, b in _chunks(start, end, days_per_call):
        rows += _td_check(get(f"{TD_URL}/time_series", dict(
            symbol=symbol, interval=interval, start_date=f"{a:%Y-%m-%d} 00:00:00", end_date=f"{b:%Y-%m-%d} 23:59:59",
            timezone="America/New_York", outputsize=5000, apikey=apikey)))
    if not rows:
        raise ApiError(f"Twelve Data returned no {interval} bars for {symbol} {start}..{end}")
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"])
    cols = ["datetime", "open", "high", "low", "close"] + (["volume"] if "volume" in df else [])
    df = df[cols].drop_duplicates("datetime").sort_values("datetime")
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def twelve_data_dividends(symbol: str, start, end, apikey: str, out: str, http_get=None) -> str:
    """{"dividends": [{"ex_date", "amount"}]} (the format ExDateHistory reads)."""
    get = http_get or http_get_json
    j = get(f"{TD_URL}/dividends", dict(symbol=symbol, start_date=f"{pd.Timestamp(start):%Y-%m-%d}",
                                         end_date=f"{pd.Timestamp(end):%Y-%m-%d}", apikey=apikey))
    if j.get("status") == "error":
        raise ApiError(f"Twelve Data: {j.get('message')}")
    divs = sorted(({"ex_date": d["ex_date"], "amount": float(d["amount"])} for d in j.get("dividends", [])),
                  key=lambda d: d["ex_date"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"symbol": symbol, "dividends": divs}, indent=1))
    return out


def fred_series(series_id: str, start, end, apikey: str, out: str, http_get=None) -> str:
    """CSV date,value (missing '.' -> empty)."""
    get = http_get or http_get_json
    j = get(FRED_URL, dict(series_id=series_id, api_key=apikey, file_type="json",
                           observation_start=f"{pd.Timestamp(start):%Y-%m-%d}",
                           observation_end=f"{pd.Timestamp(end):%Y-%m-%d}"))
    if "observations" not in j:
        raise ApiError(f"FRED: {j.get('error_message', 'no observations')}")
    df = pd.DataFrame(j["observations"])[["date", "value"]]
    df["value"] = pd.to_numeric(df["value"].replace(".", np.nan), errors="coerce")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
