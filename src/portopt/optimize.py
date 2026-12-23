"""Mean-variance optimization."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import sparse
from scipy.optimize import linprog, minimize


def portfolio_return(weights: ArrayLike, mu: ArrayLike) -> float:
    return float(np.dot(weights, mu))


def portfolio_volatility(weights: ArrayLike, cov: ArrayLike) -> float:
    w = np.asarray(weights)
    return float(np.sqrt(w @ np.asarray(cov) @ w))


def sharpe_ratio(
    weights: ArrayLike, mu: ArrayLike, cov: ArrayLike, risk_free_rate: float = 0.0
) -> float:
    return (portfolio_return(weights, mu) - risk_free_rate) / portfolio_volatility(weights, cov)


def check_bounds(n: int, min_weight: float, max_weight: float) -> None:
    if not 0 <= min_weight <= max_weight <= 1:
        raise ValueError("Weight limits must satisfy 0 <= minimum <= maximum <= 1.")
    if min_weight * n > 1 + 1e-12 or max_weight * n < 1 - 1e-12:
        raise ValueError(f"Weight limits cannot add up to 100% across {n} assets.")


def _solve(
    objective: Callable[[np.ndarray], float],
    index: pd.Index,
    min_weight: float,
    max_weight: float,
    extra: list[dict] | None = None,
    start: np.ndarray | None = None,
) -> pd.Series:
    n = len(index)
    check_bounds(n, min_weight, max_weight)
    equal = np.full(n, 1 / n)
    first = equal if start is None else start
    # The solver can stall from one starting point, so try others before giving up.
    others = np.random.default_rng(0).dirichlet(np.ones(n), 3)
    attempts = [(first, 1e-12), (equal, 1e-9), *((point, 1e-9) for point in others)]
    for point, tolerance in attempts:
        result = minimize(
            objective,
            point,
            method="SLSQP",
            bounds=[(min_weight, max_weight)] * n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}, *(extra or [])],
            options={"ftol": tolerance, "maxiter": 1000},
        )
        if result.success:
            break
    else:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.clip(result.x, min_weight, max_weight)
    return pd.Series(weights / weights.sum(), index=index)


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_free_rate: float = 0.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.Series:
    """Weights with the highest Sharpe ratio, labelled by ticker.

    When nothing is expected to beat cash every Sharpe ratio is negative, and the "best"
    one belongs to the most volatile portfolio. That answer is refused.
    """
    if (mu <= risk_free_rate).all():
        raise ValueError("No asset is expected to earn more than the risk-free rate.")
    return _solve(
        lambda w: -sharpe_ratio(w, mu, cov, risk_free_rate), mu.index, min_weight, max_weight
    )


def max_sharpe_or_safest(
    mu: pd.Series, cov: pd.DataFrame, risk_free_rate: float = 0.0, max_weight: float = 1.0
) -> pd.Series:
    """For rules that must always hold something: the lowest risk mix when nothing beats cash."""
    if (mu <= risk_free_rate).all():
        return min_variance(cov, max_weight=max_weight)
    return max_sharpe(mu, cov, risk_free_rate, max_weight=max_weight)


def min_variance(cov: pd.DataFrame, min_weight: float = 0.0, max_weight: float = 1.0) -> pd.Series:
    matrix = cov.to_numpy()
    return _solve(lambda w: float(w @ matrix @ w), cov.index, min_weight, max_weight)


def highest_return(mu: pd.Series, min_weight: float = 0.0, max_weight: float = 1.0) -> pd.Series:
    check_bounds(len(mu), min_weight, max_weight)
    result = linprog(
        -mu.to_numpy(),
        A_eq=np.ones((1, len(mu))),
        b_eq=[1],
        bounds=[(min_weight, max_weight)] * len(mu),
    )
    return pd.Series(result.x, index=mu.index)


def min_cvar(returns: pd.DataFrame, confidence: float = 0.95) -> pd.Series:
    """Long-only weights with the lowest historical CVaR, as an exact linear program."""
    values = returns.to_numpy()
    days, n = values.shape
    # Variables: weights, the VaR level, and each day's loss beyond that level.
    cost = np.concatenate([np.zeros(n), [1.0], np.full(days, 1 / ((1 - confidence) * days))])
    upper = sparse.hstack([sparse.csr_matrix(-values), -np.ones((days, 1)), -sparse.identity(days)])
    total = np.concatenate([np.ones(n), np.zeros(days + 1)])[None, :]
    result = linprog(
        cost,
        A_ub=upper.tocsr(),
        b_ub=np.zeros(days),
        A_eq=total,
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)] + [(0, None)] * days,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = np.clip(result.x[:n], 0, None)
    return pd.Series(weights / weights.sum(), index=returns.columns)


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    points: int = 40,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Lowest volatility portfolio for each target return, plus its weights."""
    matrix = cov.to_numpy()
    low = min_variance(cov, min_weight, max_weight)
    high = highest_return(mu, min_weight, max_weight)
    rows = []
    start = low.to_numpy()
    for target in np.linspace(portfolio_return(low, mu), portfolio_return(high, mu), points):
        constraint = {"type": "eq", "fun": lambda w, t=target: w @ mu.to_numpy() - t}
        try:
            weights = _solve(
                lambda w: float(w @ matrix @ w),
                mu.index,
                min_weight,
                max_weight,
                [constraint],
                start,
            )
        except RuntimeError:
            continue
        start = weights.to_numpy()
        rows.append(
            {
                "return": portfolio_return(weights, mu),
                "volatility": portfolio_volatility(weights, cov),
                **weights.to_dict(),
            }
        )
    return pd.DataFrame(rows)


def random_portfolios(
    count: int, mu: pd.Series, cov: pd.DataFrame, risk_free_rate: float = 0.0, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Random long-only portfolios: rows (return, volatility, Sharpe) and the weights."""
    weights = np.random.default_rng(seed).random((count, len(mu)))
    weights /= weights.sum(axis=1, keepdims=True)
    rets = weights @ np.asarray(mu)
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, np.asarray(cov), weights))
    return np.vstack([rets, vols, (rets - risk_free_rate) / vols]), weights
