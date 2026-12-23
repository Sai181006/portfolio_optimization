"""Where a portfolio's risk really comes from."""

import numpy as np
import pandas as pd

from portopt import estimators
from portopt.optimize import portfolio_volatility


def risk_shares(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Each holding's share of portfolio variance. Shares add up to 100%.

    A share is negative when a holding offsets the others.
    """
    w = weights.reindex(returns.columns).to_numpy()
    cov = estimators.ledoit_wolf_covariance(returns).to_numpy()
    pull = cov @ w
    return pd.Series(w * pull / float(w @ pull), index=returns.columns)


def volatility(returns: pd.DataFrame, weights: pd.Series) -> float:
    """Expected yearly volatility at these weights."""
    cov = estimators.ledoit_wolf_covariance(returns)
    return portfolio_volatility(weights.reindex(cov.index), cov)


def effective_number(shares: pd.Series) -> float:
    """How many equal-sized holdings would be this concentrated (inverse Herfindahl)."""
    positive = shares.clip(lower=0)
    positive = positive / positive.sum()
    return float(1 / np.sum(positive**2))


def close_pairs(returns: pd.DataFrame, threshold: float) -> list[tuple[str, str, float]]:
    """Pairs of holdings that move together, strongest first."""
    table = returns.corr().to_numpy()
    names = list(returns.columns)
    pairs = [
        (names[i], names[j], float(table[i, j]))
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if table[i, j] >= threshold
    ]
    return sorted(pairs, key=lambda item: -item[2])


def betas(returns: pd.DataFrame, market: pd.Series) -> pd.Series:
    """How far each holding has moved for each 1% move in the market."""
    joined = returns.join(market.rename("_market"), how="inner").dropna()
    if len(joined) < 60:
        raise ValueError("Fewer than 60 days overlap with the benchmark.")
    centred = joined["_market"] - joined["_market"].mean()
    variance = float(np.sum(centred**2))
    return joined[returns.columns].apply(lambda column: float(np.sum(centred * column)) / variance)
