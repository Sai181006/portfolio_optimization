import numpy as np

TRADING_DAYS = 252


def simulate_portfolio(
    initial_value, mean_return, volatility, time_horizon=1, num_simulations=5000, seed=42
):
    """
    Simulate portfolio values with Geometric Brownian Motion.

    Returns an array of shape (steps + 1, num_simulations); row 0 is the start value.
    """
    if initial_value <= 0:
        raise ValueError("Initial investment must be positive.")

    dt = 1 / TRADING_DAYS
    num_steps = round(time_horizon * TRADING_DAYS)
    shocks = np.random.default_rng(seed).standard_normal((num_steps, num_simulations))
    log_steps = (mean_return - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * shocks

    paths = np.vstack([np.zeros(num_simulations), np.cumsum(log_steps, axis=0)])
    return initial_value * np.exp(paths)


def calculate_var(simulation_results, confidence_level=0.95):
    """Value at Risk: loss that is exceeded with probability 1 - confidence_level."""
    initial = simulation_results[0, 0]
    threshold = np.percentile(simulation_results[-1], (1 - confidence_level) * 100)
    return float(initial - threshold)


def calculate_cvar(simulation_results, confidence_level=0.95):
    """Conditional VaR: average loss in the worst 1 - confidence_level outcomes."""
    initial = simulation_results[0, 0]
    final = simulation_results[-1]
    threshold = np.percentile(final, (1 - confidence_level) * 100)
    return float(initial - final[final <= threshold].mean())
