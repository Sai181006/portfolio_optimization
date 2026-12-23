"""Enter, upload or save holdings."""

import streamlit as st

from portopt import holdings, sample
from views import common

EXCHANGES = {"India, NSE (.NS)": ".NS", "India, BSE (.BO)": ".BO", "US or already included": ""}

st.title("My holdings")
st.write(
    "What you enter is kept in memory while you use the app and never saved. Only tickers are "
    "sent out, to look up prices. Download your holdings below to load them again next time."
)
suffix = EXCHANGES[
    st.radio(
        "Where do these shares trade?",
        list(EXCHANGES),
        # Saved holdings already carry their exchange. Adding .NS to AAPL would break them.
        index=0 if common.is_demo() else 2,
        horizontal=True,
        help="Added to tickers without an exchange, so INFY becomes INFY.NS.",
    )
]


def use(lots: list[holdings.Lot]) -> None:
    st.session_state[common.LOTS] = tuple(lots)
    st.switch_page("views/overview.py")


upload_tab, type_tab = st.tabs(["Upload a broker file", "Type them in"])
with upload_tab:
    upload = st.file_uploader(
        "CSV file",
        type="csv",
        help="Needs a ticker (or symbol, or instrument) and a quantity. Average cost and "
        "purchase date are optional. If your broker gives an Excel file, save it as CSV.",
    )
    if st.button("Use this file", type="primary", disabled=upload is None) and upload:
        try:
            lots = holdings.read_csv(upload.getvalue(), suffix)
        except ValueError as error:
            st.error(str(error))
        else:
            use(lots)
with type_tab:
    current = st.session_state.get(common.LOTS) or sample.demo_lots()
    st.caption(
        "One row per purchase. Average cost and date are optional, but gains, yearly return and "
        "tax need them. Use the currency each share trades in."
    )
    edited = st.data_editor(
        holdings.to_table(current),
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn(required=True),
            "Quantity": st.column_config.NumberColumn(min_value=0.0, required=True),
            "Average cost": st.column_config.NumberColumn(min_value=0.0),
            "Bought on": st.column_config.DateColumn(format="DD MMM YYYY"),
        },
    )
    if common.is_demo():
        st.caption("These are the made-up demo rows. Replace them with your own.")
    if st.button("Use these holdings", type="primary"):
        try:
            lots = holdings.parse_lots(edited, suffix)
        except ValueError as error:
            st.error(str(error))
        else:
            use(lots)

if not common.is_demo():
    st.divider()
    one, two = st.columns(2)
    one.download_button(
        "Download my holdings",
        holdings.to_table(st.session_state[common.LOTS]).to_csv(index=False),
        "holdings.csv",
        "text/csv",
    )
    if two.button("Back to the demo"):
        del st.session_state[common.LOTS]
        st.rerun()
