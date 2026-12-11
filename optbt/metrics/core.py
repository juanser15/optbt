"""Account-level metrics on daily account returns (fraction of account equity per trading day).

Conventions (same as hmm_surface.account_metrics):
  vol    = std(acct) x sqrt(252)
  Sharpe = mean(acct - cash) / std(acct) x sqrt(252)     (excess over T-bills; NaN when std is 0)
  Sortino= mean(acct - cash) / downside std of (acct - cash) x sqrt(252)
  CAGR   = final equity ^ (365.25 / calendar days) - 1, equity = cumprod(1 + acct)
  max DD = min(equity / running max - 1); Calmar = CAGR / |max DD|
Snapshot-stamped input (several stamps per day) is summed per calendar day first."""
from __future__ import annotations

import numpy as np
import pandas as pd

SQ = np.sqrt(252.0)


def to_daily(r: pd.Series) -> pd.Series:
    """Sum per calendar day; index normalized to midnight."""
    r = r.astype(float)
    idx = pd.DatetimeIndex(r.index)
    if (idx == idx.normalize()).all() and idx.is_unique:
        return pd.Series(r.to_numpy(), index=idx)
    return r.groupby(idx.normalize()).sum()


def equity(acct: pd.Series) -> pd.Series:
    return (1.0 + acct.astype(float)).cumprod()


def drawdown(eq: pd.Series) -> pd.Series:
    """Against the running peak of an equity curve that starts from capital 1 (a first-day loss is a drawdown)."""
    return eq / eq.cummax().clip(lower=1.0) - 1.0


def _max_dd_days(eq: pd.Series) -> int:
    under = (eq < eq.cummax().clip(lower=1.0) - 1e-15).to_numpy()
    best = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        best = max(best, cur)
    return int(best)


def monthly_returns(acct: pd.Series) -> pd.Series:
    return (1.0 + acct).groupby(acct.index.to_period("M")).prod() - 1.0


def annual_returns(acct: pd.Series) -> pd.Series:
    a = to_daily(acct)
    return (1.0 + a).groupby(a.index.year).prod() - 1.0


def rolling_sharpe(acct: pd.Series, cash: pd.Series, window: int = 252) -> pd.Series:
    a = to_daily(acct)
    ex = a - cash.reindex(a.index).ffill().fillna(0.0)
    sd = a.rolling(window).std()
    return (ex.rolling(window).mean() / sd.where(sd > 0)) * SQ


def summarize(acct: pd.Series, cash: pd.Series, spy: pd.Series | None = None, trades: int | None = None) -> dict:
    a = to_daily(acct)
    if a.empty:
        raise ValueError("empty return series")
    c = cash.reindex(a.index).ffill().fillna(0.0)
    ex = a - c
    eq = equity(a)
    yrs = (a.index[-1] - a.index[0]).days / 365.25
    sd = float(a.std()) if len(a) > 1 else 0.0
    sd = 0.0 if sd < 1e-14 else sd  # a constant series has float-noise std
    down = ex[ex < 0]
    dsd = float(np.sqrt((down ** 2).sum() / max(len(ex) - 1, 1))) if len(down) else 0.0
    mdd = float(drawdown(eq).min())
    cagr = float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else np.nan
    mo = monthly_returns(a)
    beta = corr = np.nan
    if spy is not None:
        s = to_daily(spy).reindex(a.index).fillna(0.0)
        if s.std() > 0 and sd > 0:
            beta = float(np.cov(a, s)[0, 1] / np.var(s, ddof=1))
            corr = float(np.corrcoef(a, s)[0, 1])
    return dict(start=a.index[0], end=a.index[-1], years=float(yrs), cagr=cagr,
                vol=float(sd * SQ),
                sharpe=float(ex.mean() / sd * SQ) if sd > 0 else np.nan,
                sortino=float(ex.mean() / dsd * SQ) if dsd > 0 else np.nan,
                max_dd=mdd, max_dd_days=_max_dd_days(eq),
                calmar=float(cagr / abs(mdd)) if mdd < 0 else np.nan,
                worst_month=float(mo.min()), pct_pos_months=float((mo > 0).mean()),
                beta=beta, corr=corr, trades=None if trades is None else int(trades))
