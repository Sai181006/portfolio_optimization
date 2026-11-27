import numpy as np
import pandas as pd
import pytest

from portopt import var_backtest


def noise(days=1200, seed=5):
    values = np.random.default_rng(seed).normal(0, 0.01, days)
    return pd.Series(values, index=pd.bdate_range("2018-01-01", periods=days))


@pytest.mark.parametrize("model", var_backtest.MODELS)
def test_forecasts_use_only_the_past(model):
    series = noise(700)
    changed = series.copy()
    changed.iloc[650:] = -0.2
    a = var_backtest.forecast_var(series, model, window=500)
    b = var_backtest.forecast_var(changed, model, window=500)
    pd.testing.assert_series_equal(a.iloc[:151], b.iloc[:151])
    assert (a > 0).all()


def test_correct_model_passes():
    table = var_backtest.evaluate(noise(2000, seed=3), models=("normal",))
    assert table.loc["normal", "Result"] == "Pass"


def test_kupiec_rejects_too_many_breaches():
    breaches = np.zeros(1000, dtype=bool)
    breaches[::10] = True
    assert var_backtest.kupiec_test(breaches) < 0.001
    breaches[:] = False
    breaches[::20] = True
    assert var_backtest.kupiec_test(breaches) == pytest.approx(1)


def test_christoffersen_rejects_clusters():
    clustered = np.zeros(1000, dtype=bool)
    clustered[100:150] = True
    assert var_backtest.christoffersen_test(clustered) < 0.001


def test_bad_inputs():
    with pytest.raises(ValueError):
        var_backtest.forecast_var(noise(100), "normal")
    with pytest.raises(ValueError):
        var_backtest.forecast_var(noise(700), "magic", window=500)
