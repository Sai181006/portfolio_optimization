import numpy as np
import pandas as pd
import pytest

TICKERS = ["ZED", "ABC", "MID", "QRS"]


def make_prices(days=900, seed=7, tickers=TICKERS):
    """Synthetic, reproducible prices so tests never touch the network."""
    rng = np.random.default_rng(seed)
    n = len(tickers)
    vols = np.linspace(0.008, 0.02, n)
    corr = np.full((n, n), 0.35)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(vols, vols)
    returns = rng.multivariate_normal(np.linspace(0.0003, 0.0008, n), cov, size=days)
    index = pd.bdate_range("2019-01-01", periods=days)
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index, columns=tickers)


@pytest.fixture
def prices():
    return make_prices()


@pytest.fixture
def returns(prices):
    return prices.pct_change().dropna()


@pytest.fixture
def csv_file(prices, tmp_path):
    path = tmp_path / "prices.csv"
    prices.to_csv(path)
    return path
