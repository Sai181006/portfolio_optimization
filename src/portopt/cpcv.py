"""Combinatorial purged cross-validation.

A walk-forward backtest gives one history. Here the data is cut into folds, every
combination of test folds is held out in turn, and the pieces are stitched into
several complete test paths. The spread of Sharpe ratios across paths shows how much
a single figure depends on luck. Days next to a test fold are dropped from training.

Training data can come after the test period, so this measures robustness. It is not
a record of what could have been traded; the walk-forward backtest is.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from skfolio.model_selection import CombinatorialPurgedCV

from portopt import metrics
from portopt.strategies import BASELINE, STRATEGIES, Strategy


def path_returns(
    returns: pd.DataFrame,
    strategy: Strategy,
    folds: int = 8,
    test_folds: int = 2,
    purge: int = 5,
    embargo: int = 5,
    rates: pd.Series | None = None,
) -> pd.DataFrame:
    """Out-of-sample daily returns, one column per test path."""
    if len(returns) < folds * 40:
        raise ValueError(f"Need at least {folds * 40} days of returns.")
    splitter = CombinatorialPurgedCV(
        n_folds=folds, n_test_folds=test_folds, purged_size=purge, embargo_size=embargo
    )
    splits = list(splitter.split(returns))
    path_ids = splitter.get_path_ids()
    paths = np.full((len(returns), splitter.n_test_paths), np.nan)
    for number, (train, tests) in enumerate(splits):
        rate = 0.0 if rates is None else float(rates.iloc[train].mean())
        weights = strategy(returns.iloc[train], rate).to_numpy()
        for position, test in enumerate(tests):
            paths[test, path_ids[number, position]] = returns.iloc[test].to_numpy() @ weights
    return pd.DataFrame(paths, index=returns.index).dropna()


def evaluate(
    returns: pd.DataFrame,
    strategies: Mapping[str, Strategy] | None = None,
    rates: pd.Series | None = None,
    baseline: str = BASELINE,
    **settings,
) -> pd.DataFrame:
    """
    The spread of Sharpe ratios over the test paths for each strategy.

    Weights are held constant within each test fold and trading costs are ignored.
    """
    chosen = dict(strategies or STRATEGIES)
    if baseline not in chosen:
        raise ValueError(f"The strategies must include the baseline '{baseline}'.")
    ratios = {}
    for name, strategy in chosen.items():
        paths = path_returns(returns, strategy, rates=rates, **settings)
        ratios[name] = np.array(
            [metrics.sharpe(metrics.excess_returns(paths[c], rates)) for c in paths]
        )
    rows = {
        name: {
            "Median Sharpe": float(np.median(values)),
            "Lowest": float(values.min()),
            "Highest": float(values.max()),
            "Paths ahead": "-"
            if name == baseline
            else f"{int((values > ratios[baseline]).sum())}/{len(values)}",
        }
        for name, values in ratios.items()
    }
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.sort_values("Median Sharpe", ascending=False)
