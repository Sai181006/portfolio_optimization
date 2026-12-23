import pytest
from tests_support import make_prices

from portopt import jobs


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


@pytest.fixture(autouse=True)
def in_thread(monkeypatch):
    """Run the slow test in a thread, starting fresh each time. test_jobs.py uses processes."""
    runner = jobs.Runner(workers=0)
    monkeypatch.setattr(jobs, "runner", runner)
    yield runner
    runner.close()
