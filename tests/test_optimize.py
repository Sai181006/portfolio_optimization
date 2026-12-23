import warnings

import numpy as np
import pandas as pd
import pytest
from tests_support import make_prices

from portopt import estimators, optimize, stability, strategies
from portopt.strategies import STRATEGIES


def test_two_asset_solution_matches_theory():
    mu = pd.Series([0.10, 0.16], index=["A", "B"])
    cov = pd.DataFrame([[0.04, 0.012], [0.012, 0.09]], index=mu.index, columns=mu.index)
    raw = np.linalg.solve(cov, mu - 0.02)
    weights = optimize.max_sharpe(mu, cov, 0.02)
    np.testing.assert_allclose(weights, raw / raw.sum(), atol=1e-4)


def test_weights_are_valid_and_labelled(returns):
    weights = optimize.max_sharpe(*estimators.estimate(returns))
    assert list(weights.index) == list(returns.columns)
    assert weights.sum() == pytest.approx(1)
    assert weights.between(0, 1).all()


def test_weight_limits_are_respected(returns):
    weights = optimize.max_sharpe(*estimators.estimate(returns), 0.0, 0.1, 0.4)
    assert weights.between(0.1 - 1e-9, 0.4 + 1e-9).all()


def test_impossible_limits_fail(returns):
    with pytest.raises(ValueError, match="cannot add up"):
        optimize.min_variance(estimators.sample_covariance(returns), max_weight=0.2)


def test_min_variance_matches_theory():
    cov = pd.DataFrame([[0.04, 0.006], [0.006, 0.09]], index=["A", "B"], columns=["A", "B"])
    raw = np.linalg.solve(cov, np.ones(2))
    np.testing.assert_allclose(optimize.min_variance(cov), raw / raw.sum(), atol=1e-5)


def test_frontier_is_increasing_and_efficient(returns):
    mu, cov = estimators.estimate(returns, "historical", "sample")
    frontier = optimize.efficient_frontier(mu, cov, points=15)
    assert len(frontier) >= 13
    assert frontier["return"].is_monotonic_increasing
    assert (np.diff(frontier["volatility"]) >= -1e-6).all()
    best = optimize.sharpe_ratio(optimize.max_sharpe(mu, cov), mu, cov)
    assert (frontier["return"] / frontier["volatility"]).max() <= best + 1e-6


def test_optimum_beats_random_portfolios(returns):
    mu, cov = estimators.estimate(returns)
    best = optimize.sharpe_ratio(optimize.max_sharpe(mu, cov, 0.03), mu, cov, 0.03)
    results, _ = optimize.random_portfolios(2000, mu, cov, 0.03)
    assert best >= results[2].max() - 1e-8


def test_shrinkage_reduces_turnover():
    returns = make_prices(days=1500).pct_change().dropna()
    sample = stability.rolling_weights(returns, "historical", "sample")
    shrunk = stability.rolling_weights(returns, "bayes_stein", "ledoit_wolf")
    assert stability.average_turnover(shrunk) < stability.average_turnover(sample)


def test_stability_needs_enough_history(returns):
    with pytest.raises(ValueError):
        stability.rolling_weights(returns, "historical", "sample", window=2000)


def test_exact_cvar_matches_skfolio(returns):
    exact = optimize.min_cvar(returns)
    library = STRATEGIES["Minimum CVaR"](returns, 0.0)

    def tail_loss(weights):
        losses = np.sort(-(returns @ weights).to_numpy())
        return losses[-45:].mean()

    assert exact.sum() == pytest.approx(1)
    assert tail_loss(exact) == pytest.approx(tail_loss(library), rel=1e-3)


def test_inaccurate_solution_is_replaced(returns, monkeypatch):
    def inaccurate(history, rate):
        warnings.warn("Solution may be inaccurate. Try another solver.", stacklevel=2)

    monkeypatch.setattr(strategies, "_cvar_solver", inaccurate)
    weights = strategies.min_cvar(returns, 0.0)
    pd.testing.assert_series_equal(weights, optimize.min_cvar(returns))


def test_solver_retries_before_failing(returns, monkeypatch):
    real = optimize.minimize
    calls = []

    def stalls_once(*args, **kwargs):
        calls.append(1)
        result = real(*args, **kwargs)
        result.success = len(calls) > 1
        return result

    monkeypatch.setattr(optimize, "minimize", stalls_once)
    optimize.min_variance(estimators.sample_covariance(returns))
    assert len(calls) == 2


def test_max_sharpe_refuses_when_cash_is_better():
    # The old answer was 100% in the riskiest asset.
    mu = pd.Series([0.01, 0.02], index=["A", "B"])
    cov = pd.DataFrame([[0.01, 0.0], [0.0, 0.09]], index=mu.index, columns=mu.index)
    with pytest.raises(ValueError, match="risk-free"):
        optimize.max_sharpe(mu, cov, 0.05)
    # Strategies have to hold something, so they take the calmest mix instead.
    safest = optimize.max_sharpe_or_safest(mu, cov, 0.05)
    pd.testing.assert_series_equal(safest, optimize.min_variance(cov))
