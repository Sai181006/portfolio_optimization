"""State and helpers shared by the pages."""

import datetime

import streamlit as st

from portopt import jobs, portfolio, rates
from portopt.currency import money
from portopt.holdings import Lot
from portopt.portfolio import BENCHMARKS, Portfolio

LOTS = "lots"
LOAD_NOTES = "load_notes"


@st.cache_resource(show_spinner=False)
def start_worker() -> None:
    """One is enough to begin with, and each takes about 225 MB."""
    jobs.runner.warm_up(1)


@st.cache_data(ttl=3600)
def cash_rate(base: str) -> tuple[float, str]:
    return rates.default_rate(base)


# Short, so a provider that recovers is noticed. Downloads themselves are saved on disk.
@st.cache_data(ttl=300, show_spinner="Loading prices...")
def _build(lots: tuple[Lot, ...], base: str, benchmark: str, start: datetime.date) -> Portfolio:
    return portfolio.build(lots, base, benchmark or None, start)


@st.cache_data(ttl=3600, show_spinner=False)
def _demo() -> Portfolio:
    return portfolio.demo()


def is_demo() -> bool:
    return LOTS not in st.session_state


def sidebar() -> None:
    start_worker()
    with st.sidebar.expander("Settings", expanded=not is_demo()):
        if is_demo():
            st.caption("The demo portfolio is in rupees. These apply to your own holdings.")
        base = st.selectbox("Currency", list(BENCHMARKS), key="base", disabled=is_demo())
        st.text_input(
            "Compare with",
            placeholder=BENCHMARKS[base],
            key="benchmark",
            disabled=is_demo(),
            help="Any Yahoo Finance ticker. An index fund is fairer than an index, because its "
            "price includes dividends.",
        )
        st.date_input(
            "Use prices since",
            datetime.date(2018, 1, 1),
            max_value=datetime.date.today() - datetime.timedelta(days=180),
            key="start",
            disabled=is_demo(),
        )
        default, source = cash_rate(base)
        st.number_input(
            "Return on cash (%)",
            0.0,
            20.0,
            round(default * 100, 2),
            0.25,
            key=f"rate_{base}",
            help=f"What safe money earns in a year. Default: {source}.",
        )


def rate() -> float:
    return st.session_state[f"rate_{st.session_state['base']}"] / 100


def load() -> Portfolio:
    """The current portfolio, or an explanation and a stop."""
    if is_demo():
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.info("This is a made-up portfolio with made-up prices, to show how the app works.")
        if right.button("Use my holdings", type="primary", width="stretch"):
            st.switch_page("views/holdings.py")
        return _demo()
    state = st.session_state
    try:
        found = _build(
            state[LOTS], state["base"], state["benchmark"].strip().upper(), state["start"]
        )
    except (ValueError, OSError) as error:
        st.error(str(error))
        st.page_link("views/holdings.py", label="Check my holdings", icon=":material/edit_note:")
        st.stop()
    for note in state.get(LOAD_NOTES, []):
        st.caption(note)
    st.caption(f"Prices: {found.source}")
    for note in found.notes:
        (st.warning if found.stale else st.caption)(note)
    return found


def cash(amount: float, held: Portfolio) -> str:
    # A dollar sign would start a formula in Streamlit text.
    return money(amount, held.base).replace("$", "\\$")
