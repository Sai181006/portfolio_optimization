"""Estimators for expected returns and covariance.

Sample estimates are noisy and optimizers amplify that noise, so each input has a
shrunk alternative. All outputs are annualized.
"""

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf

TRADING_DAYS = 252


def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov() * TRADING_DAYS


def _shrunk(returns: pd.DataFrame, model) -> pd.DataFrame:
    cov = model.fit(returns.to_numpy()).covariance_ * TRADING_DAYS
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    return _shrunk(returns, LedoitWolf())


def oas_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    return _shrunk(returns, OAS())


def historical_returns(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() * TRADING_DAYS


def bayes_stein_returns(returns: pd.DataFrame) -> pd.Series:
    """Jorion (1986): shrink sample means toward the minimum variance portfolio's mean."""
    days, n = returns.shape
    mean = returns.mean().to_numpy()
    cov = returns.cov().to_numpy() * (days - 1) / (days - n - 2)
    inverse = np.linalg.pinv(cov)
    ones = np.ones(n)
    target = ones @ inverse @ mean / (ones @ inverse @ ones)
    gap = mean - target
    distance = gap @ inverse @ gap
    intensity = (n + 2) / (n + 2 + days * distance)
    shrunk = (1 - intensity) * mean + intensity * target
    return pd.Series(shrunk * TRADING_DAYS, index=returns.columns)


def equilibrium_returns(
    cov: pd.DataFrame,
    market_weights: pd.Series | None = None,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """Returns implied by a reference portfolio (reverse optimization)."""
    if market_weights is None:
        market_weights = pd.Series(1 / len(cov), index=cov.index)
    weights = market_weights.reindex(cov.index)
    if weights.isna().any():
        raise ValueError("Market weights must cover every asset.")
    return risk_free_rate + risk_aversion * cov @ (weights / weights.sum())


def black_litterman_returns(
    cov: pd.DataFrame,
    views: Mapping[str, float],
    market_weights: pd.Series | None = None,
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.0,
) -> pd.Series:
    """
    Blend equilibrium returns with absolute views such as {"AAPL": 0.12}.

    View uncertainty is proportional to the asset's own variance (He and Litterman).
    """
    prior = equilibrium_returns(cov, market_weights, risk_aversion, risk_free_rate)
    if not views:
        return prior
    unknown = set(views) - set(cov.index)
    if unknown:
        raise ValueError(f"Views refer to unknown assets: {', '.join(sorted(unknown))}")

    picks = np.array([[float(a == name) for a in cov.index] for name in views])
    q = np.array(list(views.values()))
    scaled = tau * cov.to_numpy()
    omega = np.diag(np.diag(picks @ scaled @ picks.T))
    gain = scaled @ picks.T @ np.linalg.inv(picks @ scaled @ picks.T + omega)
    posterior = prior.to_numpy() + gain @ (q - picks @ prior.to_numpy())
    return pd.Series(posterior, index=cov.index)


COVARIANCE = {
    "sample": sample_covariance,
    "ledoit_wolf": ledoit_wolf_covariance,
    "oas": oas_covariance,
}
RETURNS = ("historical", "bayes_stein", "equilibrium", "black_litterman")


def parse_views(items: Iterable[str]) -> dict[str, float]:
    """Read views such as "AAPL=0.12" (expected annual return of 12%)."""
    views = {}
    for item in items:
        if not item.strip():
            continue
        name, separator, value = item.partition("=")
        try:
            number = float(value)
        except ValueError:
            number = np.nan
        if not separator or not name.strip() or not np.isfinite(number):
            raise ValueError(f"Write each view as TICKER=0.12, not '{item.strip()}'.")
        views[name.strip().upper()] = number
    return views


def estimate(
    returns: pd.DataFrame,
    return_method: str = "bayes_stein",
    cov_method: str = "ledoit_wolf",
    risk_free_rate: float = 0.0,
    views: Mapping[str, float] | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Expected returns and covariance using the named methods."""
    if cov_method not in COVARIANCE:
        raise ValueError(f"Covariance method must be one of: {', '.join(COVARIANCE)}")
    if views and return_method != "black_litterman":
        raise ValueError("Views need the black_litterman return method.")
    cov = COVARIANCE[cov_method](returns)
    if return_method == "historical":
        mu = historical_returns(returns)
    elif return_method == "bayes_stein":
        mu = bayes_stein_returns(returns)
    elif return_method == "equilibrium":
        mu = equilibrium_returns(cov, risk_free_rate=risk_free_rate)
    elif return_method == "black_litterman":
        mu = black_litterman_returns(cov, views or {}, risk_free_rate=risk_free_rate)
    else:
        raise ValueError(f"Return method must be one of: {', '.join(RETURNS)}")
    return mu, cov
