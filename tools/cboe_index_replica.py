"""Replicate Cboe BXM / PUT with SPY options on one or more stores and compare with the official index.

    python tools/cboe_index_replica.py --store databento=store_db_full --store cboe=store \
        --idx /home/claude/cboe_idx --out reports/index_replica/replica-v1 [--start 2013-04-19]

Proxy, not a clone: SPY options (PM-settled, American) instead of SPX (AM SOQ, European); the strike is the one
nearest the spot (Cboe: just above for BXM, just below for PUT); roll on the opex session, settle at the SPY close.
Account: BXM = SPY total return + short-call P&L per 100 shares; PUT = 3M T-bills + short-put P&L on S*100 notional.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from optbt.data.market import MarketData
from optbt.data.store import ChainStore
from optbt.engine.loop import run
from optbt.metrics.core import summarize
from optbt.metrics.standard import benchmark
from optbt.web.spec import strategy_from_dict

INDEXES = {
    "BXM": dict(mode="overlay", leg={"type": "C", "by": "moneyness", "value": 1.0, "qty": -1}),
    "PUT": dict(mode="standalone", leg={"type": "P", "by": "moneyness", "value": 1.0, "qty": -1}),
    # CLL 95-110 collar: long 3-month 95% put rolled quarterly (held to expiry) + short 1-month 110% call monthly
    "CLL": dict(mode="overlay", parts=[
        dict(leg={"type": "P", "by": "moneyness", "value": 0.95, "qty": 1}, quarterly=True),
        dict(leg={"type": "C", "by": "moneyness", "value": 1.10, "qty": -1})]),
}


def first_quarterly_opex(start) -> pd.Timestamp:
    d = pd.Timestamp(start)
    for k in range(0, 15):
        m = (d + pd.DateOffset(months=k)).replace(day=1)
        if m.month in (3, 6, 9, 12):
            fri = m + pd.Timedelta(days=(4 - m.weekday()) % 7 + 14)
            if fri >= d.normalize():
                return fri
    raise ValueError(start)


def spec(leg, spread_frac=0.0, per_contract=0.0):
    return {"underlying": "SPY", "schedule": {"kind": "monthly_opex"}, "tenor": {"kind": "nearest_monthly", "min_dte": 20},
            "legs": [leg], "contracts": 1, "hedge": "none", "settle": "close", "exit": None,
            "costs": {"spread_frac": spread_frac, "per_contract": per_contract}}


def official(path: Path, name: str) -> pd.Series:
    d = pd.read_csv(path / f"{name}_History.csv")
    s = pd.Series(d[name].astype(float).values, index=pd.to_datetime(d["DATE"], format="%m/%d/%Y")).sort_index()
    return s[~s.index.duplicated()].pct_change().dropna()


def replica(root: str, idx: str, start, end, costs=(0.0, 0.0)) -> tuple[pd.Series, pd.Series, dict]:
    from dataclasses import replace
    from optbt.spec.rules import KeepIf
    from optbt.spec.strategy import TargetDTE
    st, mk = ChainStore(root, clock="daily"), MarketData(root, clock="daily")
    cfg = INDEXES[idx]
    parts = cfg.get("parts") or [dict(leg=cfg["leg"])]
    rs, trades, qa = [], 0, {}
    s0 = first_quarterly_opex(start or st.calendar[0]) - pd.Timedelta(days=1) if "parts" in cfg else start
    for p in parts:
        strat = strategy_from_dict(spec(p["leg"], *costs))
        if p.get("quarterly"):  # 3-month put bought on the quarterly opex and held to its expiry
            strat = replace(strat, tenor=TargetDTE(91), rules=(KeepIf(lambda row: True, min_dte=1),))
        res = run(strat, st, mk, s0, end)
        rs.append(res.daily.ret.groupby(res.daily.index.normalize()).sum())
        trades += int((res.ledger.reason != "expiry").sum()) if len(res.ledger) else 0
        qa.update({f"{p['leg']['type']}_{k}": v for k, v in res.qa.items() if isinstance(v, (int, float))})
    r = pd.concat(rs, axis=1).fillna(0.0).sum(axis=1)
    spy, cash = benchmark(mk, r.index)
    acct = (spy + r) if cfg["mode"] == "overlay" else (cash + r)
    return acct, cash, dict(trades=trades, qa=qa, execution_mode=getattr(st, "execution_mode", "C_quotes"),
                            data_version=st.data_version)


def stats(a: pd.Series, cash: pd.Series, trades) -> dict:
    m = summarize(a, cash, trades=trades)
    return {k: m.get(k) for k in ("cagr", "sharpe", "vol", "max_dd", "trades")}


def compare(rep: pd.Series, off: pd.Series) -> dict:
    # the official history skips some sessions: compound the replica between the official dates (never drop days)
    eq = (1 + rep).cumprod()
    eq = pd.concat([pd.Series([1.0], index=[rep.index[0] - pd.Timedelta(days=1)]), eq])
    dates = off.index[(off.index > rep.index[0]) & (off.index <= rep.index[-1])]
    r_on = eq.reindex(eq.index.union(dates)).ffill().reindex(dates)
    r_on = r_on / r_on.shift(1) - 1
    j = pd.concat([r_on.rename("rep"), off.reindex(dates).rename("off")], axis=1).dropna()
    mo = (1 + j).resample("ME").prod() - 1
    yr = (1 + j).resample("YE").prod() - 1
    te = (j.rep - j.off).std() * np.sqrt(252)
    return dict(n_days=len(j), first=str(j.index[0].date()), last=str(j.index[-1].date()),
                corr_daily=float(j.rep.corr(j.off)), corr_monthly=float(mo.rep.corr(mo.off)),
                te_daily_ann=float(te), te_monthly_ann=float((mo.rep - mo.off).std() * np.sqrt(12)),
                mean_annual_gap=float((yr.rep - yr.off).mean()),
                annual={str(i.year): [float(a), float(b)] for i, a, b in zip(yr.index, yr.rep, yr.off)}), j


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", action="append", required=True, help="label=root")
    ap.add_argument("--idx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--start", default=None); ap.add_argument("--end", default=None)
    ap.add_argument("--european", action="store_true",
                    help="no early assignment of the SPY calls, as in the SPX options the indices use")
    ap.add_argument("--costs", default="0,0", help="spread_frac,per_contract")
    a = ap.parse_args(argv)
    costs = tuple(float(x) for x in a.costs.split(","))
    if a.european:
        import optbt.engine.loop as loop
        loop.EUROPEAN_ROOTS = loop.EUROPEAN_ROOTS | {"SPY"}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, series = {}, {}
    for idx in INDEXES:
        off = official(Path(a.idx), idx)
        for lab_root in a.store:
            lab, root = lab_root.split("=", 1)
            acct, cash, info = replica(root, idx, a.start, a.end, costs)
            c, j = compare(acct, off)
            offs = j.off
            R[f"{idx}|{lab}"] = dict(store=root, **info, replica=stats(j.rep, cash, info["trades"]),
                                    official=stats(offs, cash, 0), tracking=c)
            series[f"{idx}|{lab}"] = j
            print(idx, lab, json.dumps(R[f"{idx}|{lab}"]["replica"]), json.dumps(R[f"{idx}|{lab}"]["official"]),
                  "corr_d %.3f corr_m %.3f TE %.1f%%" % (c["corr_daily"], c["corr_monthly"], 100 * c["te_daily_ann"]),
                  flush=True)
    (out / "summary.json").write_text(json.dumps(R, indent=1, default=str))
    pd.concat({k: v for k, v in series.items()}, axis=1).to_parquet(out / "daily.parquet")
    return R


if __name__ == "__main__":
    main()
