"""Monte Carlo simulation and tail risk."""

import numpy as np

TRADING_DAYS = 252


def simulate_gbm(
    initial_value: float,
    mean_return: float,
    volatility: float,
    years: float = 1.0,
    paths: int = 5000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate portfolio values with Geometric Brownian Motion.

    Returns an array of shape (steps + 1, paths); row 0 is the start value.
    """
    if initial_value <= 0:
        raise ValueError("Initial investment must be positive.")
    dt = 1 / TRADING_DAYS
    steps = round(years * TRADING_DAYS)
    shocks = np.random.default_rng(seed).standard_normal((steps, paths))
    log_steps = (mean_return - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * shocks
    log_paths = np.vstack([np.zeros(paths), np.cumsum(log_steps, axis=0)])
    return initial_value * np.exp(log_paths)


def value_at_risk(simulations: np.ndarray, confidence: float = 0.95) -> float:
    """Loss that is exceeded with probability 1 - confidence."""
    threshold = np.percentile(simulations[-1], (1 - confidence) * 100)
    return float(simulations[0, 0] - threshold)


def conditional_value_at_risk(simulations: np.ndarray, confidence: float = 0.95) -> float:
    """Average loss in the worst 1 - confidence outcomes."""
    final = simulations[-1]
    threshold = np.percentile(final, (1 - confidence) * 100)
    return float(simulations[0, 0] - final[final <= threshold].mean())
