"""Standard backtest metrics on daily returns (fraction of notional per trading day)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADE_REASONS = ("open", "close", "restrike_open", "restrike_close", "exit_close")


def benchmark(market, days: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """SPY total return per day (close + dividend on the ex-date) and cash (3M T-bill / 252) on `days`."""
    days = pd.DatetimeIndex(days).normalize()
    px = market.close_series.reindex(days).ffill()
    div = market.dividends.reindex(days).fillna(0.0)
    spy = ((px + div) / px.shift(1) - 1).fillna(0.0)
    cash = market.rate_series.reindex(days).ffill() / 252.0
    return spy, cash


def standard(daily_ret: pd.Series, spy_ret: pd.Series, cash: pd.Series, ledger: pd.DataFrame,
             hedge_shares: pd.Series | None = None, stock_costs: float = 0.0) -> dict:
    """Metrics of an overlay whose daily return `ret` is P&L over notional (already an excess return: only the stock
    hedge is financed). The account holds the notional in T-bills, so account return = cash + ret.
    CAGR, vol and max drawdown are on the account; Sharpe = mean(ret) / std(ret) x sqrt(252); beta of ret to SPY.
    Snapshot-stamped input is first summed per day. Trades: option legs opened/closed (expiry settlements excluded)
    and stock hedge changes; costs in $ (options + stock)."""
    r = daily_ret.astype(float)
    if not (r.index == r.index.normalize()).all():
        r = r.groupby(r.index.normalize()).sum()
    cash = cash.reindex(r.index).ffill().fillna(0.0)
    spy = spy_ret.reindex(r.index).fillna(0.0)
    acct = cash + r
    eq = (1.0 + acct).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    n_stock = 0
    if hedge_shares is not None and len(hedge_shares):
        n_stock = int((np.abs(np.diff(np.r_[0.0, hedge_shares.to_numpy(float)])) > 1e-9).sum())
    return dict(cagr=float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else np.nan,
                vol=float(acct.std() * np.sqrt(252)),
                sharpe=float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
                max_dd=float((eq / eq.cummax() - 1).min()),
                beta=float(np.cov(r, spy)[0, 1] / np.var(spy, ddof=1)) if spy.std() > 0 else np.nan,
                n_option_trades=int(ledger.reason.isin(TRADE_REASONS).sum()),
                n_stock_trades=n_stock,
                costs_paid=float(ledger.cost.sum() + stock_costs),
                days=int(len(r)), years=float(yrs))
