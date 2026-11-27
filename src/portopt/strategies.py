"""Allocation rules compared by the backtest.

Each strategy maps a window of past daily returns and the current risk-free rate to
long-only weights. HRP, risk parity and mean-CVaR come from skfolio.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from skfolio import RiskMeasure
from skfolio.optimization import (
    HierarchicalRiskParity,
    MeanRisk,
    ObjectiveFunction,
    RiskBudgeting,
)

from portopt import estimators, optimize

Strategy = Callable[[pd.DataFrame, float], pd.Series]
BASELINE = "Equal weight"


def equal_weight(returns: pd.DataFrame, rate: float) -> pd.Series:
    return pd.Series(1 / returns.shape[1], index=returns.columns)


def min_variance(returns: pd.DataFrame, rate: float) -> pd.Series:
    return optimize.min_variance(estimators.ledoit_wolf_covariance(returns))


def _max_sharpe(return_method: str, cov_method: str) -> Strategy:
    def strategy(returns: pd.DataFrame, rate: float) -> pd.Series:
        mu, cov = estimators.estimate(returns, return_method, cov_method, rate)
        return optimize.max_sharpe(mu, cov, rate)

    return strategy


def _from_skfolio(factory: Callable) -> Strategy:
    def strategy(returns: pd.DataFrame, rate: float) -> pd.Series:
        weights = np.clip(factory().fit(returns).weights_, 0, None)
        return pd.Series(weights / weights.sum(), index=returns.columns)

    return strategy


STRATEGIES: dict[str, Strategy] = {
    BASELINE: equal_weight,
    "Minimum variance": min_variance,
    "Max Sharpe (sample)": _max_sharpe("historical", "sample"),
    "Max Sharpe (shrunk)": _max_sharpe("bayes_stein", "ledoit_wolf"),
    "Hierarchical risk parity": _from_skfolio(HierarchicalRiskParity),
    "Risk parity": _from_skfolio(lambda: RiskBudgeting(risk_measure=RiskMeasure.VARIANCE)),
    "Minimum CVaR": _from_skfolio(
        lambda: MeanRisk(
            risk_measure=RiskMeasure.CVAR,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
        )
    ),
}
