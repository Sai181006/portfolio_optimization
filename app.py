import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import get_stock_data, calculate_returns
from src.portfolio import (
    calculate_mean_returns,
    calculate_covariance_matrix,
    maximize_sharpe_ratio,
    portfolio_return,
    portfolio_volatility,
    generate_random_portfolios
)
from src.monte_carlo import simulate_portfolio


st.title("📈 Portfolio Optimization & Risk Analysis")

# ----------------------------
# User Inputs
# ----------------------------

tickers_input = st.text_input(
    "Enter stock tickers (comma separated)",
    "AAPL,GOOG,MSFT"
)

import datetime

start_date = st.date_input(
    "Start Date",
    value=datetime.date(2020, 1, 1)
)

end_date = st.date_input(
    "End Date",
    value=datetime.date(2024, 1, 1)
)
if start_date >= end_date:
    st.error("Start date must be earlier than end date.")
    st.stop()

initial_investment = st.number_input(
    "Initial Investment",
    value=100000
)

if st.button("Run Analysis"):

    tickers = [t.strip().upper() for t in tickers_input.split(",")]

    prices = get_stock_data(
        tickers,
        str(start_date),
        str(end_date)
    )

    returns = calculate_returns(prices)

    mean_returns = calculate_mean_returns(returns)
    cov_matrix = calculate_covariance_matrix(returns)

    optimal_weights = maximize_sharpe_ratio(mean_returns, cov_matrix)

    opt_return = portfolio_return(optimal_weights, mean_returns)
    opt_vol = portfolio_volatility(optimal_weights, cov_matrix)

    st.subheader("Optimal Portfolio Allocation")

    for ticker, weight in zip(tickers, optimal_weights):
        st.write(f"{ticker}: {weight:.2%}")

    st.write("Expected Annual Return:", round(opt_return, 4))
    st.write("Expected Volatility:", round(opt_vol, 4))

    # ----------------------------
    # Efficient Frontier Plot
    # ----------------------------

    results, _ = generate_random_portfolios(
        5000,
        mean_returns,
        cov_matrix
    )

    fig1, ax1 = plt.subplots()
    ax1.scatter(results[1], results[0], c=results[2], cmap="viridis")
    ax1.set_xlabel("Volatility")
    ax1.set_ylabel("Return")
    ax1.set_title("Efficient Frontier")

    ax1.scatter(opt_vol, opt_return, color="red", marker="*", s=200)

    st.pyplot(fig1)

    # ----------------------------
    # Monte Carlo Simulation
    # ----------------------------

    simulations = simulate_portfolio(
        initial_investment,
        opt_return,
        opt_vol,
        time_horizon=1,
        num_simulations=5000
    )

    final_values = simulations[-1]
    var_threshold = np.percentile(final_values, 5)

    st.subheader("Monte Carlo Risk Analysis")

    fig2, ax2 = plt.subplots()
    ax2.hist(final_values, bins=50, alpha=0.7)
    ax2.axvline(var_threshold, color="red", linestyle="--")
    ax2.set_title("Portfolio Value Distribution (1 Year)")

    st.pyplot(fig2)

    st.write("95% Value at Risk (VaR):",
             round(initial_investment - var_threshold, 2))