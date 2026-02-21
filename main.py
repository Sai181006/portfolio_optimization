from src.data_loader import get_stock_data, calculate_returns
from src.portfolio import (
    calculate_mean_returns,
    calculate_covariance_matrix,
    maximize_sharpe_ratio,
    portfolio_return,
    portfolio_volatility
)
from src.monte_carlo import simulate_portfolio, calculate_var

import numpy as np


def run_analysis():

    tickers = ["AAPL", "GOOG", "MSFT"]
    initial_investment = 100000

    prices = get_stock_data(tickers, "2020-01-01", "2024-01-01")
    returns = calculate_returns(prices)

    mean_returns = calculate_mean_returns(returns)
    cov_matrix = calculate_covariance_matrix(returns)

    optimal_weights = maximize_sharpe_ratio(mean_returns, cov_matrix)

    opt_return = portfolio_return(optimal_weights, mean_returns)
    opt_vol = portfolio_volatility(optimal_weights, cov_matrix)

    simulations = simulate_portfolio(
        initial_investment,
        opt_return,
        opt_vol,
        time_horizon=1,
        num_simulations=5000
    )

    var_95 = calculate_var(simulations, confidence_level=0.95)

    print("\n===== Portfolio Optimization Results =====")
    print("Optimal Weights:", optimal_weights)
    print("Expected Annual Return:", opt_return)
    print("Expected Volatility:", opt_vol)
    print("95% VaR:", initial_investment - var_95)


if __name__ == "__main__":
    run_analysis()