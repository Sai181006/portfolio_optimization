"""Synthetic prices so the app can be explored without a data connection."""

import numpy as np
import pandas as pd


def sample_prices(days: int = 1800, seed: int = 11) -> pd.DataFrame:
    """Random correlated prices for four made-up assets. Not market data."""
    rng = np.random.default_rng(seed)
    names = ["GROWTH", "VALUE", "BONDS", "GOLD"]
    vols = np.array([0.014, 0.011, 0.004, 0.009])
    means = np.array([0.0006, 0.0004, 0.0001, 0.0002])
    corr = np.array(
        [
            [1.0, 0.7, -0.2, 0.0],
            [0.7, 1.0, -0.1, 0.1],
            [-0.2, -0.1, 1.0, 0.2],
            [0.0, 0.1, 0.2, 1.0],
        ]
    )
    returns = rng.multivariate_normal(means, corr * np.outer(vols, vols), size=days)
    index = pd.bdate_range(end="2025-12-31", periods=days)
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index, columns=names)
