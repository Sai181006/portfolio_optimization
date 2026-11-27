import numpy as np
import pandas as pd
import pytest

from portopt import backtest, verdict
from portopt.strategies import BASELINE, STRATEGIES


def series(mean, seed, days=1500):
    values = np.random.default_rng(seed).normal(mean, 0.01, days)
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=days))


def test_identical_series_show_no_difference():
    a = series(0.0005, 1)
    test = verdict.sharpe_difference(a, a, samples=300)
    assert test["difference"] == 0
    assert test["p_value"] == pytest.approx(1)


def test_clear_improvement_is_detected():
    base = series(0.0, 1)
    test = verdict.sharpe_difference(base + 0.002, base, samples=500)
    assert test["low"] > 0
    assert test["p_value"] < 0.01


def test_holm_adjustment():
    adjusted = verdict.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.5})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.08, "c": 0.5})


def test_deflated_sharpe_is_stricter():
    a = series(0.0006, 3)
    trials = np.array([-0.05, 0.0, 0.03, 0.06, 0.08])
    assert verdict.deflated_sharpe(a, trials) < verdict.probabilistic_sharpe(a)
    assert verdict.deflated_sharpe(a, trials[:1]) == verdict.probabilistic_sharpe(a)


def test_yearly_wins():
    base = series(0.0, 1)
    wins, years = verdict.yearly_wins(base + 0.001, base)
    assert wins == years >= 5


@pytest.mark.parametrize(
    "p,difference,costly,expected",
    [
        (0.01, 0.4, 0.2, "Better"),
        (0.01, 0.4, -0.1, "Better only at low cost"),
        (0.01, -0.4, -0.5, "Worse"),
        (0.4, 0.4, 0.2, "Not proven"),
    ],
)
def test_labels(p, difference, costly, expected):
    row = pd.Series(
        {"Adjusted p": p, "Sharpe difference": difference, "Difference at high cost": costly}
    )
    assert verdict.label(row) == expected


def test_evaluate_and_conclusion(returns):
    names = [BASELINE, "Minimum variance", "Max Sharpe (sample)"]
    results = backtest.run_all(returns, {n: STRATEGIES[n] for n in names}, window=400)
    table = verdict.evaluate(results, samples=200)
    assert table.loc[BASELINE, "Verdict"] == "Baseline"
    assert set(table.index) == set(names)
    assert "of 2 strategies" in verdict.conclusion(table)


def test_evaluate_needs_baseline():
    with pytest.raises(ValueError):
        verdict.evaluate({})
