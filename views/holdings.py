"""Enter, upload or save holdings."""

from urllib.parse import urlsplit

import streamlit as st

from portopt import broker, data, holdings, sample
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


def use(lots: list[holdings.Lot], notes: list[str] | None = None) -> None:
    st.session_state[common.LOTS] = tuple(lots)
    st.session_state[common.LOAD_NOTES] = notes or []
    st.switch_page("views/overview.py")


def zerodha() -> None:
    """Only on the user's own computer: the keys belong to one person's account."""
    found = broker.keys()
    if found is None or urlsplit(st.context.url or "").hostname not in ("localhost", "127.0.0.1"):
        return
    reply = st.query_params.to_dict()
    if "request_token" in reply or "status" in reply:
        st.query_params.clear()  # so that a refresh does not send a used token again
        try:
            broker.logins.finish(reply.get("state", ""))
            if reply.get("status") != "success":
                raise broker.BrokerError("The Zerodha login was cancelled.")
            with st.spinner("Loading your holdings from Zerodha..."):
                lots, notes = broker.load(found, reply.get("request_token", ""))
        except broker.BrokerError as error:
            st.error(str(error))
        else:
            use(lots, notes)
    st.link_button("Load from Zerodha", broker.logins.start(found.key))
    st.caption("You log in on Zerodha's own site. The app reads your holdings once, then logs out.")


zerodha()
upload_tab, type_tab, paper_tab = st.tabs(
    ["Upload a broker file", "Type them in", "Try real shares"]
)
with paper_tab:
    st.write(
        "No shares yet? Load a pretend portfolio of five real Indian shares and funds, as if "
        "bought at the real prices of past days. Prices are adjusted for dividends and splits, "
        "so gains include dividends."
    )
    if st.button("Load the pretend portfolio", type="primary"):
        try:
            with st.spinner("Loading prices..."):
                pretend = sample.paper_lots(data.fetch_prices, st.session_state["start"])
        except (ValueError, IndexError, OSError) as error:
            st.error(str(error))
        else:
            use(pretend, ["This is a pretend portfolio with real prices."])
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
        st.session_state.pop(common.LOAD_NOTES, None)
        st.rerun()
