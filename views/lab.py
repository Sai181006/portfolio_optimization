"""Explore optimizers and backtests on any list of tickers, not just your holdings."""

import datetime
import io
import warnings

import streamlit as st

from portopt import (
    charts,
    currency,
    data,
    estimators,
    explain,
    factors,
    optimize,
    rates,
    report,
    risk,
    sample,
    scenarios,
    var_backtest,
)
from portopt.strategies import STRATEGIES

CUSTOM = "Max Sharpe (custom settings)"
SOURCES = ("Market data", "Upload CSV", "Sample data (synthetic)")


@st.cache_data(ttl=3600)
def latest_rate():
    return rates.latest_rate()


# Short, so a provider that recovers is noticed. Downloads themselves are saved on disk.
@st.cache_data(ttl=300, show_spinner="Loading prices...")
def load_prices(source, tickers, start, end, upload):
    origin = None
    found = ()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        if source == SOURCES[0]:
            names = data.parse_tickers(tickers)
            if len({currency.currency_of(name) for name in names}) > 1:
                raise ValueError("These tickers trade in different currencies. Use one market.")
            market = data.fetch_prices(names, start, end)
            prices, origin, found = market.prices, market.summary, market.notes
        elif source == SOURCES[1]:
            if upload is None:
                raise ValueError("Choose a CSV file first.")
            prices = data.load_csv(io.BytesIO(upload))
        else:
            prices = sample.sample_prices()
    return prices, origin, [*found, *(str(w.message) for w in caught)]


@st.cache_data(show_spinner="Running the walk-forward backtest...")
def backtest_study(returns, rate, window, cost_bps, historical_rates):
    series = report.rate_series(returns.index, None if historical_rates else rate)
    return report.run_study(returns, series, window=window, cost_bps=cost_bps)


@st.cache_data(show_spinner="Writing summary...")
def summarize(metrics, verdict, conclusion):
    return explain.summarize(metrics, verdict, conclusion)


@st.cache_data(ttl=86400, show_spinner="Loading factor data...")
def load_factors():
    return factors.load_factors()


@st.cache_data(show_spinner="Checking VaR forecasts...")
def var_accuracy(series):
    return var_backtest.evaluate(series)


def allocation_tab(settings, returns, mu, cov, weights):
    rate = settings["rate"]
    ret = optimize.portfolio_return(weights, mu)
    vol = optimize.portfolio_volatility(weights, cov)
    col1, col2, col3 = st.columns(3)
    col1.metric("Expected annual return", f"{ret:.2%}")
    col2.metric("Volatility", f"{vol:.2%}")
    col3.metric("Sharpe ratio", f"{(ret - rate) / vol:.2f}")
    st.caption("These figures describe the data used for fitting. See Backtest for evidence.")
    st.plotly_chart(charts.weights_chart(weights))
    table = weights.rename("Weight").rename_axis("Asset")
    st.dataframe(table.map("{:.2%}".format))
    st.download_button("Download weights", table.to_csv(), "weights.csv", "text/csv")


def backtest_tab(settings, returns):
    col1, col2 = st.columns(2)
    longest = max(len(returns) - 63, 126)
    window = col1.number_input("Estimation window (days)", 126, longest, min(504, longest), 63)
    cost = col2.number_input("Trading cost (basis points)", 0.0, 200.0, 10.0, 5.0)
    if st.button("Run backtest"):
        st.session_state["backtest"] = (window, cost)
    if "backtest" not in st.session_state:
        st.info("Tests seven strategies on data they have not seen. Takes up to a minute.")
        return
    window, cost = st.session_state["backtest"]
    historical = settings["source"] != SOURCES[2]
    try:
        study = backtest_study(returns, settings["rate"], window, cost, historical)
    except (ValueError, OSError) as error:
        st.error(str(error))
        return
    st.success(study.conclusion)
    summary, source_note = summarize(study.metrics, study.verdict, study.conclusion)
    st.write(summary)
    st.caption(f"Summary written by: {source_note}")
    st.plotly_chart(charts.growth_chart(study.results))
    st.plotly_chart(charts.drawdown_chart(study.results))
    st.subheader("Performance")
    st.dataframe(report.format_table(study.metrics))
    st.subheader("Verdict against equal weight")
    st.dataframe(report.format_table(study.verdict))
    st.caption(
        "Better means a higher Sharpe ratio that survives a block bootstrap, a correction "
        "for testing several strategies and higher trading costs."
    )
    st.download_button("Download verdict", study.verdict.to_csv(), "verdict.csv", "text/csv")
    if historical and st.button("Show factor exposures"):
        try:
            exposures = factors.attribution(study.results, load_factors())
        except (ValueError, OSError) as error:
            st.error(f"Factor data unavailable: {error}")
        else:
            st.dataframe(exposures.map("{:.2f}".format))
            st.caption(
                "Fama-French five factor regression. Alpha is yearly; |t| below 2 means it "
                "could be chance. The factors describe US stocks only."
            )


def risk_tab(settings, returns, weights):
    investment = settings["investment"]
    method = st.selectbox("Simulation model", scenarios.METHODS, index=1)
    try:
        values = scenarios.simulate_values(returns, weights, investment, method=method)
    except ValueError as error:
        st.error(str(error))
        return
    var = risk.value_at_risk(values)
    cvar = risk.conditional_value_at_risk(values)
    col1, col2 = st.columns(2)
    col1.metric("95% Value at Risk (1 year)", f"{var:,.0f}")
    col2.metric("95% Conditional VaR (1 year)", f"{cvar:,.0f}")
    st.plotly_chart(charts.distribution_chart(values, investment, var, cvar))

    stress = scenarios.stress_test(returns, weights)
    if not stress.empty and settings["source"] != SOURCES[2]:
        st.subheader("Past crises")
        st.dataframe(stress.map("{:.1%}".format))

    if st.button("Check forecast accuracy"):
        st.session_state["accuracy"] = True
    if st.session_state.get("accuracy"):
        try:
            table = var_accuracy(scenarios.portfolio_series(returns, weights))
        except ValueError as error:
            st.error(str(error))
            return
        st.subheader("One day 95% VaR accuracy")
        st.dataframe(report.format_table(table))


st.title("Strategy lab")
st.write(
    "Compare ways of choosing weights for any list of tickers. All must trade in one currency."
)

with st.expander("Inputs", expanded="settings" not in st.session_state):
    left, middle, right = st.columns(3)
    with left:
        source = st.radio("Data", SOURCES)
        tickers = st.text_input("Tickers (comma separated)", "AAPL,GOOG,MSFT,JNJ,XOM,TLT")
        upload = st.file_uploader("Price CSV: date column, then one column per asset", type="csv")
    with middle:
        start = st.date_input("Start date", datetime.date(2018, 1, 1))
        end = st.date_input("End date", datetime.date.today())
        investment = st.number_input("Initial investment", min_value=1.0, value=100000.0)
        default_rate, rate_source = latest_rate()
        rate = (
            st.number_input(
                "Risk-free rate (%)",
                0.0,
                20.0,
                round(default_rate * 100, 2),
                0.25,
                help=rate_source,
            )
            / 100
        )
    with right:
        strategy = st.selectbox("Strategy", [CUSTOM, *STRATEGIES])
        return_method = st.selectbox("Expected returns", estimators.RETURNS, index=1)
        cov_method = st.selectbox("Covariance", list(estimators.COVARIANCE), index=1)
        view_text = st.text_input(
            "Views (black_litterman only)",
            placeholder="AAPL=0.12, TLT=0.03",
            help="Your expected yearly return for chosen assets, as decimals.",
        )
        max_weight = st.slider("Maximum weight (custom settings)", 0.1, 1.0, 1.0, 0.05)
    run = st.button("Run analysis", type="primary")

if run:
    if source == SOURCES[0] and start >= end:
        st.error("Start date must be earlier than end date.")
        st.stop()
    st.session_state.pop("backtest", None)
    st.session_state.pop("accuracy", None)
    st.session_state["settings"] = {
        "source": source,
        "tickers": tickers,
        "start": str(start),
        "end": str(end),
        "upload": upload.getvalue() if upload else None,
        "investment": investment,
        "rate": rate,
        "strategy": strategy,
        "return_method": return_method,
        "cov_method": cov_method,
        "max_weight": max_weight,
        "views": view_text if return_method == "black_litterman" else "",
    }

settings = st.session_state.get("settings")
if settings is None:
    st.info("Choose your inputs above, then select Run analysis.")
    st.stop()

try:
    prices, origin, notes = load_prices(
        *(settings[key] for key in ("source", "tickers", "start", "end", "upload"))
    )
    returns = data.calculate_returns(prices)
    views = estimators.parse_views(settings["views"].split(","))
    mu, cov = estimators.estimate(
        returns, settings["return_method"], settings["cov_method"], settings["rate"], views
    )
    custom = settings["strategy"] == CUSTOM
    limit = settings["max_weight"] if custom else 1.0
    if custom:
        weights = optimize.max_sharpe(mu, cov, settings["rate"], max_weight=limit)
    else:
        weights = STRATEGIES[settings["strategy"]](returns, settings["rate"])
except (ValueError, RuntimeError, OSError) as error:
    st.error(str(error))
    st.stop()

if origin:
    st.caption(f"Prices: {origin}")
for note in notes:
    st.warning(note)
if settings["source"] == SOURCES[2]:
    st.warning("Sample data is randomly generated. It says nothing about real markets.")

allocation, frontier, history, danger = st.tabs(["Allocation", "Frontier", "Backtest", "Risk"])
with allocation:
    allocation_tab(settings, returns, mu, cov, weights)
with frontier:
    st.plotly_chart(charts.frontier_chart(mu, cov, weights, settings["rate"], limit))
with history:
    backtest_tab(settings, returns)
with danger:
    risk_tab(settings, returns, weights)
