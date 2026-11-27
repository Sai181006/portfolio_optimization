import numpy as np
import pandas as pd
import pytest
from tests_support import make_prices

from portopt import backtest, metrics
from portopt.strategies import STRATEGIES, equal_weight


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_every_strategy_returns_valid_weights(returns, name):
    weights = STRATEGIES[name](returns.iloc[:504], 0.02)
    assert list(weights.index) == list(returns.columns)
    assert weights.sum() == pytest.approx(1)
    assert (weights >= -1e-9).all()


def test_no_look_ahead(returns):
    """Changing the future must not change earlier decisions."""
    changed = returns.copy()
    changed.iloc[700:] = changed.iloc[700:] * -3
    strategy = STRATEGIES["Max Sharpe (shrunk)"]
    a = backtest.run_backtest(returns, strategy, window=400)
    b = backtest.run_backtest(changed, strategy, window=400)
    cutoff = returns.index[700]
    pd.testing.assert_frame_equal(a.weights.loc[:cutoff], b.weights.loc[:cutoff])


def test_costs_reduce_returns(returns):
    result = backtest.run_backtest(returns, equal_weight, window=300, cost_bps=0)
    pd.testing.assert_series_equal(result.returns, result.gross_returns)
    assert result.with_cost(50).sum() < result.returns.sum()
    assert result.trades.iloc[0] == pytest.approx(1)


def test_buy_once_a_month_after_window(returns):
    result = backtest.run_backtest(returns, equal_weight, window=300)
    assert result.returns.index[0] == returns.index[300]
    months = result.trades.index.to_period("M")
    assert not months.duplicated().any()


def test_failed_strategy_keeps_weights(returns):
    def broken(history, rate):
        raise RuntimeError("no solution")

    result = backtest.run_backtest(returns, broken, window=300)
    assert result.fallbacks == len(result.trades)
    np.testing.assert_allclose(result.weights.iloc[0], 0.25)


def test_benchmark_covers_same_days():
    returns = make_prices().pct_change().dropna()
    main = backtest.run_backtest(returns, equal_weight, window=300)
    bench = backtest.benchmark(returns, {"ZED": 0.6, "ABC": 0.4}, main.returns.index)
    assert bench.returns.index.equals(main.returns.index)


def test_short_history_fails(returns):
    with pytest.raises(ValueError, match="needs more"):
        backtest.run_backtest(returns.iloc[:100], equal_weight)


def test_metrics_on_known_series():
    returns = pd.Series([0.1, -0.5, 0.2], index=pd.bdate_range("2020-01-01", periods=3))
    assert metrics.drawdown(returns).min() == pytest.approx(-0.5)
    flat = pd.Series(0.0, index=returns.index)
    assert metrics.sharpe(flat) == 0
    assert metrics.summary(returns)["Max drawdown"] == pytest.approx(-0.5)


def test_excess_returns_use_prior_rate():
    index = pd.bdate_range("2020-01-01", periods=3)
    rates = pd.Series([0.252, 0.504, 0.0], index=index)
    excess = metrics.excess_returns(pd.Series(0.01, index=index), rates)
    np.testing.assert_allclose(excess, [0.01, 0.009, 0.008])
