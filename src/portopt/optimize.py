"""Mean-variance optimization."""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize

TRADING_DAYS = 252


def mean_returns(returns: pd.DataFrame) -> pd.Series:
    """Annualized mean returns."""
    return returns.mean() * TRADING_DAYS


def covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Annualized sample covariance matrix."""
    return returns.cov() * TRADING_DAYS


def portfolio_return(weights: ArrayLike, mu: ArrayLike) -> float:
    return float(np.dot(weights, mu))


def portfolio_volatility(weights: ArrayLike, cov: ArrayLike) -> float:
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


def sharpe_ratio(
    weights: ArrayLike, mu: ArrayLike, cov: ArrayLike, risk_free_rate: float = 0.0
) -> float:
    return (portfolio_return(weights, mu) - risk_free_rate) / portfolio_volatility(weights, cov)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, risk_free_rate: float = 0.0) -> pd.Series:
    """Long-only weights with the highest Sharpe ratio, labelled by ticker."""
    n = len(mu)
    result = minimize(
        lambda w: -sharpe_ratio(w, mu, cov, risk_free_rate),
        np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.clip(result.x, 0, 1)
    return pd.Series(weights / weights.sum(), index=mu.index)


def random_portfolios(
    count: int, mu: pd.Series, cov: pd.DataFrame, risk_free_rate: float = 0.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Random long-only portfolios: rows (return, volatility, Sharpe) and the weights."""
    weights = np.random.default_rng(seed).random((count, len(mu)))
    weights /= weights.sum(axis=1, keepdims=True)
    rets = weights @ np.asarray(mu)
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, np.asarray(cov), weights))
    return np.vstack([rets, vols, (rets - risk_free_rate) / vols]), weights
