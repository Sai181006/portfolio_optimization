import datetime
import warnings

import matplotlib.pyplot as plt
import streamlit as st

from portopt import data, estimators, optimize, rates, risk

st.title("📈 Portfolio Optimization & Risk Analysis")
st.caption("For education only. Not investment advice. Past performance does not predict results.")

tickers_input = st.text_input("Stock tickers (comma separated)", "AAPL,GOOG,MSFT")
start_date = st.date_input("Start date", value=datetime.date(2020, 1, 1))
end_date = st.date_input("End date", value=datetime.date.today())
initial_investment = st.number_input("Initial investment", min_value=1.0, value=100000.0)
default_rate, rate_source = st.cache_data(ttl=3600)(rates.latest_rate)()
risk_free_rate = (
    st.number_input(
        "Risk-free rate (%)", 0.0, 20.0, round(default_rate * 100, 2), 0.25, help=rate_source
    )
    / 100
)
return_method = st.selectbox("Expected return estimate", estimators.RETURNS, index=1)
cov_method = st.selectbox("Covariance estimate", list(estimators.COVARIANCE), index=1)
max_weight = st.slider("Maximum weight per asset", 0.1, 1.0, 1.0, 0.05)

if start_date >= end_date:
    st.error("Start date must be earlier than end date.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def load_prices(tickers, start, end):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        prices = data.get_prices(list(tickers), start, end)
    return prices, [str(w.message) for w in caught if w.category is UserWarning]


if st.button("Run analysis"):
    try:
        tickers = data.parse_tickers(tickers_input)
        prices, notes = load_prices(tuple(tickers), str(start_date), str(end_date))
        returns = data.calculate_returns(prices)
        mu, cov = estimators.estimate(returns, return_method, cov_method, risk_free_rate)
        weights = optimize.max_sharpe(mu, cov, risk_free_rate, max_weight=max_weight)
        frontier = optimize.efficient_frontier(mu, cov, max_weight=max_weight)
    except (ValueError, RuntimeError) as error:
        st.error(str(error))
        st.stop()

    for note in notes:
        st.warning(note)

    opt_return = optimize.portfolio_return(weights, mu)
    opt_vol = optimize.portfolio_volatility(weights, cov)

    st.subheader("Optimal allocation (maximum Sharpe)")
    st.dataframe(weights.rename("Weight").map("{:.2%}".format))
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected annual return", f"{opt_return:.2%}")
    col2.metric("Volatility", f"{opt_vol:.2%}")
    col3.metric("Sharpe ratio", f"{(opt_return - risk_free_rate) / opt_vol:.2f}")

    results, _ = optimize.random_portfolios(5000, mu, cov, risk_free_rate)
    fig1, ax1 = plt.subplots()
    points = ax1.scatter(results[1], results[0], c=results[2], cmap="viridis", s=8)
    ax1.scatter(opt_vol, opt_return, color="red", marker="*", s=200, label="Max Sharpe")
    ax1.plot(frontier["volatility"], frontier["return"], color="black", label="Efficient frontier")
    ax1.set_xlabel("Volatility")
    ax1.set_ylabel("Return")
    ax1.set_title("Efficient frontier and random portfolios")
    ax1.legend()
    fig1.colorbar(points, label="Sharpe ratio")
    st.pyplot(fig1)
    plt.close(fig1)

    simulations = risk.simulate_gbm(initial_investment, opt_return, opt_vol)
    var = risk.value_at_risk(simulations)
    cvar = risk.conditional_value_at_risk(simulations)

    st.subheader("Monte Carlo risk analysis (1 year)")
    fig2, ax2 = plt.subplots()
    ax2.hist(simulations[-1], bins=50, alpha=0.7)
    ax2.axvline(initial_investment - var, color="red", linestyle="--", label="95% VaR")
    ax2.axvline(initial_investment - cvar, color="black", linestyle=":", label="95% CVaR")
    ax2.set_title("Portfolio value distribution")
    ax2.legend()
    st.pyplot(fig2)
    plt.close(fig2)

    col1, col2 = st.columns(2)
    col1.metric("95% Value at Risk", f"{var:,.0f}")
    col2.metric("95% Conditional VaR", f"{cvar:,.0f}")
