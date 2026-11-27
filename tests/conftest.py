import pytest
from tests_support import make_prices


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


@pytest.fixture(autouse=True)
def offline_rates(monkeypatch):
    monkeypatch.setattr("portopt.rates.latest_rate", lambda: (0.03, "test rate"))
