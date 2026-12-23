"""How much could I lose, and what would cause it?"""

import streamlit as st

from portopt import charts, exposure, report, scenarios, var_backtest
from portopt.currency import money
from views import common


@st.cache_data(show_spinner="Checking past forecasts...")
def accuracy(series):
    return var_backtest.evaluate(series)


st.title("What could you lose?")
held = common.load()
returns, weights = held.returns, held.weights

day = scenarios.likely_loss(returns, weights, held.total, days=1)
month = scenarios.likely_loss(returns, weights, held.total, days=21)
one, two, three, four = st.columns(4)
one.metric(
    "A bad day",
    f"-{money(day, held.base)}",
    help="On about 1 trading day in 20, expect to lose more than this (95% value at risk).",
)
two.metric(
    "A bad month",
    f"-{money(month, held.base)}",
    help="In about 1 month in 20, expect to lose more than this. Past growth is left out, so "
    "a good run does not make the risk look smaller.",
)
three.metric(
    "Yearly swings",
    f"±{exposure.volatility(returns, weights):.0%}",
    help="Yearly volatility: in about 2 years out of 3 the result lands within this range of "
    "its average.",
)
if len(weights) > 1:
    bets = exposure.effective_number(exposure.risk_shares(returns, weights))
    four.metric(
        "Real spread",
        f"{bets:.1f} of {len(weights)}",
        help="Your holdings spread risk about as well as this many equal, separate ones.",
    )

st.subheader("What if the market moves?")
market = held.benchmark_returns
if market is None:
    st.info("This needs benchmark prices.")
else:
    shock = st.slider(f"{held.benchmark_name} moves by", -50, 30, -20, 5, format="%d%%") / 100
    try:
        changes = scenarios.market_shock(exposure.betas(returns, market), held.values, shock)
    except ValueError as error:
        st.info(str(error))
    else:
        total = float(changes.sum())
        st.markdown(
            f"### {common.cash(total, held)} :gray[({total / held.total:+.0%} of the portfolio)]"
        )
        st.plotly_chart(charts.shock_chart(changes, [money(value, held.base) for value in changes]))
        st.caption(
            "Based on how each holding has moved with the market so far. In real crashes shares "
            "tend to fall together more than usual, so treat this as the mild version."
        )

st.subheader("Past crises, replayed on today's mix")
stress = scenarios.stress_test(returns, weights)
if common.is_demo():
    st.info("Shown for your own holdings. Demo prices are random, so real dates mean nothing.")
elif stress.empty:
    st.info("Your price history does not cover any of the crises on file.")
else:
    stress.insert(
        0, "On today's value", [money(v * held.total, held.base) for v in stress["Return"]]
    )
    st.dataframe(
        stress,
        column_config={
            name: st.column_config.NumberColumn(format="percent")
            for name in ("Return", "Max drawdown", "Worst day")
        },
    )

if len(weights) > 1:
    st.subheader("Which holdings move together?")
    st.plotly_chart(charts.correlation_chart(returns))
    st.caption(
        "1 means two holdings always move together, 0 means no link, and below 0 means they "
        "tend to move in opposite directions."
    )

with st.expander("Can these loss figures be trusted?"):
    st.write(
        "This checks four ways of forecasting a bad day against what really happened next. "
        "A good method is broken on about 5% of days, and not several days in a row."
    )
    if st.button("Check the forecasts"):
        try:
            st.dataframe(
                report.format_table(accuracy(scenarios.portfolio_series(returns, weights)))
            )
        except ValueError as error:
            st.error(str(error))
