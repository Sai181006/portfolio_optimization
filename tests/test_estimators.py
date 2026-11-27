import numpy as np
import pandas as pd
import pytest

from portopt import estimators


@pytest.mark.parametrize("method", list(estimators.COVARIANCE))
def test_covariance_is_symmetric_and_positive(returns, method):
    cov = estimators.COVARIANCE[method](returns)
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    assert list(cov.columns) == list(returns.columns)


def test_bayes_stein_pulls_means_together(returns):
    raw = estimators.historical_returns(returns)
    shrunk = estimators.bayes_stein_returns(returns)
    assert shrunk.std() < raw.std()


def test_black_litterman_moves_toward_view(returns):
    cov = estimators.sample_covariance(returns)
    prior = estimators.equilibrium_returns(cov)
    posterior = estimators.black_litterman_returns(cov, {"ABC": prior["ABC"] + 0.1})
    assert prior["ABC"] < posterior["ABC"] < prior["ABC"] + 0.1
    pd.testing.assert_series_equal(estimators.black_litterman_returns(cov, {}), prior)


def test_black_litterman_rejects_unknown_asset(returns):
    with pytest.raises(ValueError, match="NOPE"):
        estimators.black_litterman_returns(estimators.sample_covariance(returns), {"NOPE": 0.1})


@pytest.mark.parametrize("method", estimators.RETURNS)
def test_estimate_methods(returns, method):
    mu, cov = estimators.estimate(returns, method)
    assert list(mu.index) == list(cov.index)


def test_estimate_rejects_unknown_names(returns):
    with pytest.raises(ValueError):
        estimators.estimate(returns, "magic")
    with pytest.raises(ValueError):
        estimators.estimate(returns, cov_method="magic")


def test_parse_views():
    assert estimators.parse_views([" aapl = 0.12", "", "TLT=-0.01"]) == {
        "AAPL": 0.12,
        "TLT": -0.01,
    }


@pytest.mark.parametrize("bad", ["AAPL", "AAPL=high", "=0.1", "AAPL=nan"])
def test_parse_views_rejects_bad_text(bad):
    with pytest.raises(ValueError, match="TICKER"):
        estimators.parse_views([bad])


def test_views_change_black_litterman_estimate(returns):
    plain, _ = estimators.estimate(returns, "black_litterman")
    tilted, _ = estimators.estimate(returns, "black_litterman", views={"ABC": 0.5})
    assert tilted["ABC"] > plain["ABC"]
    with pytest.raises(ValueError, match="black_litterman"):
        estimators.estimate(returns, "historical", views={"ABC": 0.5})
