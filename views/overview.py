"""What do I own, how is it doing, and is anything wrong?"""

import pandas as pd
import streamlit as st

from portopt import charts, checkup, exposure
from portopt.checkup import Level
from portopt.currency import money
from views import common

STYLE = {
    Level.ACT: ("🔴", "Act"),
    Level.WATCH: ("🟠", "Watch"),
    Level.INFO: ("🔵", "Good to know"),
    Level.GOOD: ("🟢", "Good"),
}

st.title("Overview")
held = common.load()
table = held.positions()

moved = float((held.values * (1 - 1 / (1 + table["Day change"]))).sum())
known = table["Cost"].notna().all()
yearly = held.yearly_return()
other = held.same_money_in_benchmark()

one, two, three, four = st.columns(4)
one.metric(
    "Value",
    money(held.total, held.base),
    f"{moved / (held.total - moved):+.2%} on {held.today:%d %b}",
)
if known:
    gain = float(table["Gain"].sum())
    two.metric("Gain", money(gain, held.base), f"{gain / table['Cost'].sum():+.1%}")
else:
    two.metric("Gain", "-", help="Add the average cost of every holding to see this.")
three.metric(
    "Yearly return",
    f"{yearly:.1%}" if yearly is not None else "-",
    help="Allows for when each amount was invested (XIRR). Leaves out dividends you were paid "
    "and shares you already sold. Needs a cost and purchase date for every holding.",
)
if other:
    value, theirs = other
    four.metric(
        f"Same money in {held.benchmark_name}",
        money(value, held.base),
        f"you are {money(abs(held.total - value), held.base)} "
        f"{'ahead' if held.total >= value else 'behind'}",
        delta_color="green" if held.total >= value else "red",
        delta_arrow="up" if held.total >= value else "down",
        help="What you would have today if every purchase had gone into this fund on the same "
        "day." + (f" Its yearly return would be {theirs:.1%}." if theirs is not None else ""),
    )
else:
    four.metric(
        f"Same money in {held.benchmark_name}",
        "-",
        help="Needs a cost and purchase date for every holding, and benchmark prices since then.",
    )

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Health check")
    for finding in checkup.check(held):
        icon, word = STYLE[finding.level]
        with st.container(border=True):
            st.markdown(f"{icon} **{finding.title}** · :gray[{word}]")
            st.markdown(finding.detail.replace("$", "\\$"))
    with st.expander("How these are decided"):
        limits = checkup.Limits()
        st.markdown(
            f"- One holding above {limits.largest_holding:.0%} of the money\n"
            f"- One holding above {limits.risk_share:.0%} of the risk\n"
            f"- Two holdings whose daily moves have a correlation of {limits.correlation} or more\n"
            f"- More than {limits.beta} times the market's moves\n"
            f"- A past fall of more than {limits.fall:.0%} for this mix\n"
            f"- Recent volatility above {limits.calm} times normal\n"
            f"- Indian shares that become long term within {limits.tax_days} days\n\n"
            "These are rules of thumb, not laws."
        )
with right:
    st.subheader("Money and risk")
    if len(held.weights) > 1:
        shares = exposure.risk_shares(held.returns, held.weights)
        st.plotly_chart(charts.exposure_chart(held.weights, shares))
        st.caption(
            "Where the orange bar is longer, a holding adds more risk than its size suggests. "
            "A negative share means it softens the others' falls."
        )
    else:
        st.info("Add a second holding to see how risk is shared.")

    st.subheader("Today's mix against the market")
    if held.benchmark is None:
        st.info("No benchmark prices were found.")
    else:
        span = st.segmented_control(
            "Period", ["1 year", "3 years", "All"], default="1 year", label_visibility="collapsed"
        )
        years = {"1 year": 1, "3 years": 3}.get(span or "All")
        since = (
            held.prices.index[-1] - pd.DateOffset(years=years) if years else held.prices.index[0]
        )
        lines = {"Your holdings": held.history[since:], held.benchmark_name: held.benchmark[since:]}
        st.plotly_chart(charts.comparison_chart(lines))
        st.caption(
            "How the shares you own today would have moved. It is not your trading record, and it "
            "flatters you: you know today which shares did well."
        )

st.subheader("Holdings")
st.dataframe(
    table.sort_values("Value", ascending=False),
    column_config={
        "Quantity": st.column_config.NumberColumn(format="localized"),
        "Price": st.column_config.NumberColumn(format="localized"),
        "Value": st.column_config.NumberColumn(format="localized"),
        "Cost": st.column_config.NumberColumn(format="localized"),
        "Gain": st.column_config.NumberColumn(format="localized"),
        "Weight": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Gain %": st.column_config.NumberColumn(format="percent"),
        "Day change": st.column_config.NumberColumn(format="percent"),
    },
)
st.caption(
    f"Amounts are in {held.base}. Gains include exchange rate moves "
    "when the purchase date is known."
)
