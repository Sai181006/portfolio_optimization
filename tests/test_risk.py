import numpy as np
import pytest

from portopt import risk


def test_shape_start_and_seed():
    a = risk.simulate_gbm(100, 0.1, 0.2, years=1, paths=500)
    assert a.shape == (253, 500)
    assert (a[0] == 100).all()
    np.testing.assert_array_equal(a, risk.simulate_gbm(100, 0.1, 0.2, years=1, paths=500))


def test_mean_matches_theory():
    a = risk.simulate_gbm(100, 0.08, 0.2, paths=100_000)
    assert a[-1].mean() == pytest.approx(100 * np.exp(0.08), rel=0.005)


def test_cvar_is_at_least_var():
    a = risk.simulate_gbm(100, 0.05, 0.3)
    assert risk.conditional_value_at_risk(a) >= risk.value_at_risk(a)


def test_rejects_non_positive_investment():
    with pytest.raises(ValueError):
        risk.simulate_gbm(0, 0.05, 0.2)
