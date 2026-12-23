"""How much optimal weights move when the estimation window moves."""

import pandas as pd

from portopt import estimators, optimize


def rolling_weights(
    returns: pd.DataFrame,
    return_method: str,
    cov_method: str,
    window: int = 756,
    step: int = 63,
    risk_free_rate: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Maximum Sharpe weights for each rolling window, indexed by window end date."""
    if len(returns) < window + step:
        raise ValueError(f"Need at least {window + step} days of returns.")
    rows = {}
    for end in range(window, len(returns) + 1, step):
        sample = returns.iloc[end - window : end]
        mu, cov = estimators.estimate(sample, return_method, cov_method, risk_free_rate)
        rows[sample.index[-1]] = optimize.max_sharpe_or_safest(mu, cov, risk_free_rate, max_weight)
    return pd.DataFrame(rows).T


def average_turnover(weights: pd.DataFrame) -> float:
    """Mean fraction of the portfolio traded between consecutive windows."""
    return float(weights.diff().abs().sum(axis=1).iloc[1:].mean() / 2)
