from src.data_loader import calculate_returns, get_stock_data
from src.monte_carlo import calculate_cvar, calculate_var, simulate_portfolio
from src.portfolio import (
    calculate_covariance_matrix,
    calculate_mean_returns,
    maximize_sharpe_ratio,
    portfolio_return,
    portfolio_volatility,
)


def run_analysis(
    tickers=("AAPL", "GOOG", "MSFT"),
    start="2020-01-01",
    end="2024-01-01",
    initial_investment=100_000,
    risk_free_rate=0.0,
):
    returns = calculate_returns(get_stock_data(list(tickers), start, end))
    mean_returns = calculate_mean_returns(returns)
    cov_matrix = calculate_covariance_matrix(returns)

    weights = maximize_sharpe_ratio(mean_returns, cov_matrix, risk_free_rate)
    opt_return = portfolio_return(weights, mean_returns)
    opt_vol = portfolio_volatility(weights, cov_matrix)
    simulations = simulate_portfolio(initial_investment, opt_return, opt_vol)

    print("\n===== Portfolio Optimization Results =====")
    for ticker, weight in weights.items():
        print(f"{ticker:<8}{weight:>8.2%}")
    print(f"Expected annual return: {opt_return:.2%}")
    print(f"Expected volatility:    {opt_vol:.2%}")
    print(f"95% VaR (1 year):       {calculate_var(simulations):,.2f}")
    print(f"95% CVaR (1 year):      {calculate_cvar(simulations):,.2f}")
    print("\nFor education only. Not investment advice.")


if __name__ == "__main__":
    run_analysis()
