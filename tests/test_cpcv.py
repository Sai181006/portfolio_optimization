import numpy as np
import pytest

from portopt import cpcv
from portopt.strategies import BASELINE, STRATEGIES


def test_paths_cover_every_day_once(returns):
    paths = cpcv.path_returns(returns, STRATEGIES[BASELINE], folds=6, test_folds=2)
    assert paths.shape == (len(returns), 5)
    expected = returns.mean(axis=1)
    for column in paths:
        np.testing.assert_allclose(paths[column], expected)


def test_training_never_includes_test_days(returns):
    seen = []

    def spy(history, rate):
        seen.append(history.index)
        return STRATEGIES[BASELINE](history, rate)

    cpcv.path_returns(returns, spy, folds=6, test_folds=2, purge=5, embargo=5)
    assert len(seen) == 15
    # Two of six folds are held out, and neighbouring days are purged as well.
    assert max(len(index) for index in seen) < len(returns) * 4 / 6


def test_table_compares_with_baseline(returns):
    chosen = {name: STRATEGIES[name] for name in (BASELINE, "Minimum variance")}
    table = cpcv.evaluate(returns, chosen, folds=6)
    assert table.loc[BASELINE, "Paths ahead"] == "-"
    assert table.loc["Minimum variance", "Paths ahead"].endswith("/5")
    assert (table["Lowest"] <= table["Highest"]).all()


def test_bad_inputs(returns):
    with pytest.raises(ValueError, match="at least"):
        cpcv.evaluate(returns.iloc[:100])
    with pytest.raises(ValueError, match="baseline"):
        cpcv.evaluate(returns, {"Minimum variance": STRATEGIES["Minimum variance"]})
