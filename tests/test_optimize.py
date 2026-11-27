import numpy as np
import pandas as pd
import pytest

from portopt import optimize


def test_two_asset_solution_matches_theory():
    mu = pd.Series([0.10, 0.16], index=["A", "B"])
    cov = pd.DataFrame([[0.04, 0.012], [0.012, 0.09]], index=mu.index, columns=mu.index)
    raw = np.linalg.solve(cov, mu - 0.02)
    weights = optimize.max_sharpe(mu, cov, 0.02)
    np.testing.assert_allclose(weights, raw / raw.sum(), atol=1e-4)


def test_weights_are_valid_and_labelled(returns):
    weights = optimize.max_sharpe(
        optimize.mean_returns(returns), optimize.covariance_matrix(returns)
    )
    assert list(weights.index) == list(returns.columns)
    assert weights.sum() == pytest.approx(1)
    assert weights.between(0, 1).all()


def test_optimum_beats_random_portfolios(returns):
    mu, cov = optimize.mean_returns(returns), optimize.covariance_matrix(returns)
    best = optimize.sharpe_ratio(optimize.max_sharpe(mu, cov, 0.03), mu, cov, 0.03)
    results, _ = optimize.random_portfolios(2000, mu, cov, 0.03)
    assert best >= results[2].max() - 1e-8
