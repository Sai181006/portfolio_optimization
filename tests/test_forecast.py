import numpy as np
import pandas as pd
import pytest

from portopt import forecast


@pytest.mark.parametrize("name", list(forecast.MODELS))
def test_ml_strategy_returns_valid_weights(returns, name):
    weights = forecast.ml_strategy(forecast.MODELS[name])(returns.iloc[:600], 0.02)
    assert weights.sum() == pytest.approx(1)
    assert (weights >= 0).all()


def test_targets_stay_inside_the_window():
    """Each target is an average of later returns that are all inside the window."""
    returns = pd.DataFrame({"A": np.arange(400) / 1e4})
    _, targets = forecast.training_data(returns, step=1)
    assert len(targets) == 400 - 21 - 251
    assert targets[-1] == pytest.approx(returns["A"].iloc[-21:].mean())


def test_short_window_fails(returns):
    with pytest.raises(ValueError):
        forecast.training_data(returns.iloc[:200])
    with pytest.raises(ValueError):
        forecast.forecast_skill(returns.iloc[:500], forecast.MODELS["ML ridge"])


def test_noise_has_no_forecast_skill(returns):
    skill = forecast.forecast_skill(returns, forecast.MODELS["ML ridge"], window=500)
    assert skill["R squared vs historical mean"] < 0.2
    assert skill["Periods"] > 10
