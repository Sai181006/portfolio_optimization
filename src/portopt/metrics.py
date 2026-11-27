"""Performance measures computed from daily returns."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def excess_returns(returns: pd.Series, rates: pd.Series | None = None) -> pd.Series:
    """Daily returns minus the daily risk-free return."""
    if rates is None:
        return returns
    daily = rates.reindex(returns.index.union(rates.index)).ffill().shift(1)
    return returns - daily.reindex(returns.index).fillna(0.0) / TRADING_DAYS


def sharpe(excess: pd.Series) -> float:
    spread = excess.std()
    return float(excess.mean() / spread * np.sqrt(TRADING_DAYS)) if spread > 0 else 0.0


def sortino(excess: pd.Series) -> float:
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else 0.0


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / np.maximum(wealth.cummax(), 1.0) - 1


def cagr(returns: pd.Series) -> float:
    return float((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1)


def summary(returns: pd.Series, rates: pd.Series | None = None) -> dict[str, float]:
    excess = excess_returns(returns, rates)
    worst = float(drawdown(returns).min())
    growth = cagr(returns)
    tail = np.percentile(returns, 5)
    return {
        "CAGR": growth,
        "Volatility": float(returns.std() * np.sqrt(TRADING_DAYS)),
        "Sharpe": sharpe(excess),
        "Sortino": sortino(excess),
        "Max drawdown": worst,
        "Calmar": growth / abs(worst) if worst < 0 else 0.0,
        "Daily CVaR 95%": float(-returns[returns <= tail].mean()),
    }
