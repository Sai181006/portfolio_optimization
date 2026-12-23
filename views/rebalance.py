"""What exactly would I trade, what would it cost, and is it worth it?"""

import pandas as pd
import streamlit as st

from portopt import charts, decision, jobs, rebalance, report
from portopt.currency import money
from views import common

GOALS = {
    "Spread risk evenly": "Risk parity",
    "Same amount in each": "Equal weight",
    "Lowest risk": "Minimum variance",
    "Smallest crash losses": "Minimum CVaR",
    "Group similar holdings, then spread": "Hierarchical risk parity",
    "Best past return for the risk": "Max Sharpe (shrunk)",
}
OWN = "My own percentages"


@st.cache_data(show_spinner="Testing every target against doing nothing...")
def evidence(_held, key, rate, limit, cost_bps):
    return jobs.runner.run(decision.work(_held, rate, limit, cost_bps))


st.title("Is a change worth it?")
held = common.load()
count = len(held.weights)
if count < 2:
    st.info("Add a second holding to rebalance between them.")
    st.stop()

one, two, three = st.columns(3)
goal = one.selectbox("Aim for", [*GOALS, OWN])
mode = two.radio("How", ["Buy and sell", "Only invest new money"])
new_money = three.number_input(
    f"New money to invest ({held.base})",
    0.0,
    value=0.0 if mode == "Buy and sell" else 50_000.0,
    step=5_000.0,
    key=f"new_money_{mode}",
)
with st.expander("Limits, fees and tax"):
    a, b = st.columns(2)
    smallest = -(-100 // count)
    limit = (
        a.slider(
            "Largest holding allowed (%)",
            smallest,
            100,
            max(35, smallest),
            help="Stops a target from putting nearly everything into one calm holding.",
        )
        / 100
    )
    band = (
        b.slider(
            "Ignore differences below (%)",
            0.0,
            5.0,
            1.0,
            0.5,
            help="Skips trades too small to matter.",
        )
        / 100
    )
    india = held.base == "INR"
    usual = rebalance.INDIA_COSTS if india else rebalance.Costs()
    law = rebalance.INDIA_TAX if india else rebalance.TaxRules()
    c, d, e = st.columns(3)
    costs = rebalance.Costs(
        c.number_input("Buying costs (0.01%)", 0.0, 500.0, usual.buy_bps, 1.0),
        d.number_input("Selling costs (0.01%)", 0.0, 500.0, usual.sell_bps, 1.0),
        e.number_input("Fixed fee per sale", 0.0, 1000.0, 0.0, 1.0),
    )
    f, g, h = st.columns(3)
    tax = rebalance.TaxRules(
        f.number_input("Short-term tax (%)", 0.0, 60.0, law.short_term * 100, 0.5) / 100,
        g.number_input("Long-term tax (%)", 0.0, 60.0, law.long_term * 100, 0.5) / 100,
        h.number_input("Tax-free long-term gains", 0.0, value=float(law.exemption), step=5_000.0),
        law.cess,
    )
    st.caption(
        "Defaults are Indian delivery charges without brokerage, and the 2026-27 tax on listed "
        "shares with 4% cess. Tax assumes no other sales this year and no surcharge."
        if india
        else "Enter your own tax rates. They start at zero because they depend on where you live."
    )

try:
    if goal == OWN:
        sheet = st.data_editor(
            pd.DataFrame({"Target %": (held.weights * 100).round(1)}), width="stretch"
        )["Target %"]
        st.caption(f"Total: {sheet.sum():.1f}%. Scaled to 100%.")
        if sheet.isna().any() or sheet.sum() <= 0:
            raise ValueError("Fill in every percentage.")
        target = sheet / sheet.sum()
    else:
        target = decision.target_weights(held, GOALS[goal], common.rate(), limit)
    trades = rebalance.plan(held, target, new_money, mode == "Buy and sell", band, costs, tax)
except (ValueError, RuntimeError) as error:
    st.error(str(error))
    st.stop()

answer = st.container(border=True)

st.subheader("Trades")
if trades.trades.empty:
    st.write("Nothing to trade.")
else:
    st.dataframe(
        trades.trades,
        column_config={
            "Shares": st.column_config.NumberColumn(format="localized"),
            "Price": st.column_config.NumberColumn(format="localized"),
            "Value": st.column_config.NumberColumn(format="localized"),
            **{
                name: st.column_config.NumberColumn(format="percent")
                for name in ("Weight now", "Weight after", "Target")
            },
        },
    )
    st.download_button("Download the trade list", trades.trades.to_csv(), "trades.csv", "text/csv")
short, long = trades.gains
i, j, k = st.columns(3)
i.metric("Fees", money(trades.fees, held.base))
j.metric(
    "Tax estimate",
    money(trades.tax, held.base),
    help=f"Short-term gains {money(short, held.base)}, long-term gains {money(long, held.base)}. "
    "Oldest shares are sold first. An estimate, not tax advice.",
)
k.metric("Cash left over", money(trades.cash_left, held.base))
for note in trades.notes:
    st.caption(f":orange[:material/warning:] {note}")

after = trades.quantities * held.last_prices
st.plotly_chart(charts.change_chart(held.weights, after / after.sum()))

study, problem = None, None
if goal != OWN:
    try:
        key = (held.lots, held.today, held.base, held.source)
        study = evidence(held, key, common.rate(), limit, costs.buy_bps)
    except (ValueError, RuntimeError, jobs.Unavailable) as error:
        problem = str(error)
verdict = decision.judge(held, trades, study, GOALS.get(goal, OWN))

names = {rule: label for label, rule in GOALS.items()} | {
    "Max Sharpe (sample)": "Best past return, no safeguards"
}
with answer:
    mark = (
        ":green[:material/check_circle:]" if verdict.supported else ":orange[:material/pan_tool:]"
    )
    st.markdown(f"## {mark} {verdict.headline}")
    if study is not None:
        st.plotly_chart(
            charts.evidence_chart(study.verdict.drop(index=decision.KEEP).rename(index=names), goal)
        )
        st.caption(
            "Return for the risk taken, compared with keeping your mix. The dot is what past data "
            "showed and the bar is what could plausibly be true. A bar that crosses the yellow "
            "line means the difference may be luck."
        )
    st.markdown("\n".join(f"- {reason}" for reason in verdict.reasons))
    if goal == OWN:
        st.caption("Your own percentages are not tested on past data, only for risk and cost.")
    if problem:
        st.caption(f"Not tested on past data: {problem}")

if study is not None:
    st.subheader("Every target against doing nothing")
    shown = study.metrics[["CAGR", "Volatility", "Sharpe", "Max drawdown"]].join(
        study.verdict[["Turnover", "Adjusted p", "Verdict"]]
    )
    st.dataframe(report.format_table(shown.rename(index=names)))
    st.caption(
        "Each target chose its weights using only earlier prices, then was judged on the next "
        "month, after trading costs but before tax. All are tested together, so trying more "
        "targets does not make a lucky win more likely."
    )
