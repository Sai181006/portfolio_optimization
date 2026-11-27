import numpy as np
import pandas as pd
import pytest
from tests_support import make_prices

from portopt import risk, scenarios


@pytest.fixture
def weights(returns):
    return pd.Series(0.25, index=returns.columns)


@pytest.mark.parametrize("method", scenarios.METHODS)
def test_methods_produce_reproducible_paths(returns, weights, method):
    settings = {"method": method, "steps": 30, "paths": 400}
    a = scenarios.simulate_values(returns, weights, 1000, **settings)
    assert a.shape == (31, 400)
    assert (a[0] == 1000).all()
    assert (a > 0).all()
    np.testing.assert_array_equal(a, scenarios.simulate_values(returns, weights, 1000, **settings))


def test_normal_matches_portfolio_moments(returns, weights):
    draws = scenarios.simulate_returns(returns, weights, "normal", steps=200, paths=2000)
    series = scenarios.portfolio_series(returns, weights)
    assert draws.std() == pytest.approx(series.std(), rel=0.02)
    assert draws.mean() == pytest.approx(series.mean(), abs=1e-4)


def test_student_t_has_fatter_tails():
    rng = np.random.default_rng(0)
    heavy = pd.DataFrame(0.007 * rng.standard_t(3, (3000, 2)), columns=["A", "B"])
    w = pd.Series([0.5, 0.5], index=heavy.columns)
    normal = scenarios.simulate_returns(heavy, w, "normal", steps=1, paths=200_000)
    student = scenarios.simulate_returns(heavy, w, "student_t", steps=1, paths=200_000)
    assert np.quantile(student, 0.001) < np.quantile(normal, 0.001)


def test_simulation_works_with_risk_metrics(returns, weights):
    values = scenarios.simulate_values(returns, weights, 100, paths=500)
    assert risk.conditional_value_at_risk(values) >= risk.value_at_risk(values)


def test_bad_inputs(returns, weights):
    with pytest.raises(ValueError):
        scenarios.simulate_returns(returns, weights, "magic")
    with pytest.raises(ValueError):
        scenarios.simulate_values(returns, weights, -5)


def test_stress_only_reports_covered_periods(returns, weights):
    long = make_prices(days=1100).pct_change().dropna()
    covered = scenarios.stress_test(long, weights)
    assert list(covered.index) == ["COVID crash 2020", "Rate rises 2022"]
    short = make_prices(days=200).pct_change().dropna()
    assert scenarios.stress_test(short, weights).empty
