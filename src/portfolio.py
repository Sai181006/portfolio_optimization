import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def calculate_mean_returns(returns):
    """Annualized mean returns."""
    return returns.mean() * TRADING_DAYS


def calculate_covariance_matrix(returns):
    """Annualized covariance matrix."""
    return returns.cov() * TRADING_DAYS


def portfolio_return(weights, mean_returns):
    """Expected portfolio return."""
    return float(np.dot(weights, mean_returns))


def portfolio_volatility(weights, covariance_matrix):
    """Portfolio standard deviation."""
    weights = np.asarray(weights)
    return float(np.sqrt(weights @ np.asarray(covariance_matrix) @ weights))


def sharpe_ratio(weights, mean_returns, covariance_matrix, risk_free_rate=0.0):
    """Excess return per unit of volatility."""
    excess = portfolio_return(weights, mean_returns) - risk_free_rate
    return excess / portfolio_volatility(weights, covariance_matrix)


def maximize_sharpe_ratio(mean_returns, covariance_matrix, risk_free_rate=0.0):
    """Long-only weights with the highest Sharpe ratio, labelled by ticker."""
    num_assets = len(mean_returns)

    result = minimize(
        lambda w: -sharpe_ratio(w, mean_returns, covariance_matrix, risk_free_rate),
        np.full(num_assets, 1 / num_assets),
        method="SLSQP",
        bounds=[(0, 1)] * num_assets,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    weights = np.clip(result.x, 0, 1)
    return pd.Series(weights / weights.sum(), index=mean_returns.index)


def generate_random_portfolios(
    num_portfolios, mean_returns, covariance_matrix, risk_free_rate=0.0, seed=42
):
    """
    Random long-only portfolios.

    Returns an array with rows (return, volatility, Sharpe) and the weight matrix.
    """
    rng = np.random.default_rng(seed)
    weights = rng.random((num_portfolios, len(mean_returns)))
    weights /= weights.sum(axis=1, keepdims=True)

    returns = weights @ np.asarray(mean_returns)
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, np.asarray(covariance_matrix), weights))
    sharpes = (returns - risk_free_rate) / vols

    return np.vstack([returns, vols, sharpes]), weights
