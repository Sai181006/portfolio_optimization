"""Machine learning return forecasts, tested under the same rules as every strategy.

At each rebalance the model sees only the estimation window. A training row is used
only when its whole target period ends inside that window, so nothing leaks from the
period being predicted.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from portopt import estimators, optimize
from portopt.strategies import Strategy

HORIZON = 21
LOOKBACKS = (21, 63, 126, 252)
TRADING_DAYS = 252

MODELS: dict[str, Callable] = {
    "ML ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "ML boosting": lambda: HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.03, max_iter=100, min_samples_leaf=50, random_state=0
    ),
}


def features(returns: pd.DataFrame) -> np.ndarray:
    """Momentum and volatility per day and asset, shaped (days, assets, features)."""
    columns = [returns.rolling(n).mean().to_numpy() for n in LOOKBACKS]
    columns += [returns.rolling(n).std().to_numpy() for n in LOOKBACKS[:2]]
    return np.stack(columns, axis=-1)


def training_data(returns: pd.DataFrame, step: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Feature rows paired with the average return over the following HORIZON days."""
    x = features(returns)
    values = returns.to_numpy()
    first = max(LOOKBACKS) - 1
    days = range(first, len(returns) - HORIZON, step)
    if len(days) == 0:
        raise ValueError(f"The window needs more than {first + HORIZON} days.")
    rows = np.concatenate([x[t] for t in days])
    targets = np.concatenate([values[t + 1 : t + 1 + HORIZON].mean(axis=0) for t in days])
    return rows, targets


def predict_returns(returns: pd.DataFrame, factory: Callable) -> pd.Series:
    """Annualized forecast of each asset's return over the next period."""
    rows, targets = training_data(returns)
    model = factory().fit(rows, targets)
    forecast = model.predict(features(returns)[-1])
    return pd.Series(forecast * TRADING_DAYS, index=returns.columns)


def ml_strategy(factory: Callable) -> Strategy:
    """Maximum Sharpe weights using forecast returns and a shrunk covariance."""

    def strategy(returns: pd.DataFrame, rate: float) -> pd.Series:
        mu = predict_returns(returns, factory)
        cov = estimators.ledoit_wolf_covariance(returns)
        return optimize.max_sharpe_or_safest(mu, cov, rate)

    return strategy


def forecast_skill(returns: pd.DataFrame, factory: Callable, window: int = 756) -> dict[str, float]:
    """Out-of-sample accuracy of the forecasts at each non-overlapping period."""
    predicted, actual, naive, correlations = [], [], [], []
    for end in range(window, len(returns) - HORIZON, HORIZON):
        history = returns.iloc[end - window : end]
        guess = predict_returns(history, factory).to_numpy() / TRADING_DAYS
        truth = returns.iloc[end : end + HORIZON].mean().to_numpy()
        predicted.append(guess)
        actual.append(truth)
        naive.append(history.mean().to_numpy())
        if np.std(guess) > 0:
            ranks = pd.Series(guess).rank().corr(pd.Series(truth).rank())
            correlations.append(ranks)
    if not actual:
        raise ValueError("Not enough data to score the forecasts.")
    p, a, n = (np.concatenate(v) for v in (predicted, actual, naive))
    return {
        "R squared vs historical mean": float(1 - np.sum((a - p) ** 2) / np.sum((a - n) ** 2)),
        "Rank correlation": float(np.nanmean(correlations)) if correlations else 0.0,
        "Periods": len(actual),
    }
