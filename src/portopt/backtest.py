"""Walk-forward backtest with periodic rebalancing and trading costs.

Weights chosen for a day use only returns observed before that day.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portopt.strategies import STRATEGIES, Strategy

TRADING_DAYS = 252

logger = logging.getLogger(__name__)


@dataclass
class Result:
    returns: pd.Series  # daily returns after costs
    gross_returns: pd.Series  # daily returns before costs
    trades: pd.Series  # fraction of the portfolio traded, indexed by rebalance date
    weights: pd.DataFrame  # target weights at each rebalance
    fallbacks: int = 0

    def with_cost(self, cost_bps: float) -> pd.Series:
        """Daily returns under a different proportional trading cost."""
        cost = self.trades.reindex(self.gross_returns.index, fill_value=0.0) * cost_bps / 1e4
        return (1 + self.gross_returns) * (1 - cost) - 1

    @property
    def annual_turnover(self) -> float:
        """One-way turnover per year, excluding the first purchase."""
        years = len(self.gross_returns) / TRADING_DAYS
        return float(self.trades.iloc[1:].sum() / 2 / years)


def rebalance_dates(index: pd.DatetimeIndex, window: int, frequency: str = "M") -> pd.DatetimeIndex:
    """First trading day of each period once a full estimation window is available."""
    tradable = index[window:]
    first = ~tradable.to_period(frequency).duplicated()
    return tradable[first]


def run_backtest(
    returns: pd.DataFrame,
    strategy: Strategy,
    window: int = 504,
    frequency: str = "M",
    cost_bps: float = 10.0,
    rates: pd.Series | None = None,
) -> Result:
    if len(returns) <= window + 21:
        raise ValueError(f"Backtest needs more than {window + 21} days of returns.")
    if rates is None:
        rates = pd.Series(0.0, index=returns.index)
    # The rate known on a decision date is the previous day's.
    known = rates.reindex(returns.index.union(rates.index)).ffill().shift(1)
    known = known.reindex(returns.index).fillna(0.0)

    dates = rebalance_dates(pd.DatetimeIndex(returns.index), window, frequency)
    start = returns.index.get_loc(dates[0])
    values = returns.to_numpy()
    held = np.zeros(returns.shape[1])
    gross, trades, targets, fallbacks = [], {}, {}, 0
    scheduled = set(dates)

    for i in range(start, len(returns)):
        day = returns.index[i]
        if day in scheduled:
            history = returns.iloc[i - window : i]
            try:
                target = strategy(history, float(known.iloc[i])).to_numpy()
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                logger.warning("%s: keeping previous weights (%s)", day.date(), error)
                fallbacks += 1
                target = held if held.sum() > 0 else np.full(len(held), 1 / len(held))
            trades[day] = float(np.abs(target - held).sum())
            targets[day] = target
            held = target.copy()
        daily = float(held @ values[i])
        gross.append(daily)
        held = held * (1 + values[i]) / (1 + daily)  # weights drift with prices

    index = returns.index[start:]
    result = Result(
        returns=pd.Series(dtype=float),
        gross_returns=pd.Series(gross, index=index),
        trades=pd.Series(trades),
        weights=pd.DataFrame.from_dict(targets, orient="index", columns=returns.columns),
        fallbacks=fallbacks,
    )
    result.returns = result.with_cost(cost_bps)
    return result


def run_all(
    returns: pd.DataFrame,
    strategies: Mapping[str, Strategy] | None = None,
    **settings,
) -> dict[str, Result]:
    return {
        name: run_backtest(returns, strategy, **settings)
        for name, strategy in (strategies or STRATEGIES).items()
    }


def benchmark(
    returns: pd.DataFrame, weights: Mapping[str, float], index: pd.Index, **settings
) -> Result:
    """A fixed-weight benchmark traded over the same days as the strategies."""
    subset = returns[list(weights)]
    window = int(subset.index.get_loc(index[0]))
    target = pd.Series(dict(weights))
    settings["window"] = window
    return run_backtest(subset, lambda history, rate: target, **settings)
