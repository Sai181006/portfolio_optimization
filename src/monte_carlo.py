import numpy as np


def simulate_portfolio(
    initial_value,
    mean_return,
    volatility,
    time_horizon,
    num_simulations
):
    """
    Simulates future portfolio values using Geometric Brownian Motion.
    """

    dt = 1 / 252  # daily step
    num_steps = int(time_horizon * 252)

    simulation_results = np.zeros((num_steps, num_simulations))

    for sim in range(num_simulations):
        prices = np.zeros(num_steps)
        prices[0] = initial_value

        for t in range(1, num_steps):
            random_shock = np.random.normal()
            prices[t] = prices[t - 1] * np.exp(
                (mean_return - 0.5 * volatility**2) * dt +
                volatility * np.sqrt(dt) * random_shock
            )

        simulation_results[:, sim] = prices

    return simulation_results
def calculate_var(simulation_results, confidence_level=0.95):
    """
    Calculates Value at Risk from simulation results.
    """

    final_values = simulation_results[-1]
    var = np.percentile(final_values, (1 - confidence_level) * 100)

    return var