"""Web app: uv run streamlit run app.py

This file only lays out the shared settings and the list of pages. Pages live in views/
and do no calculations of their own; those are in src/portopt.
"""

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent / "src"), str(Path(__file__).parent)]

# Worker processes (see jobs.py) load this file under another name. Without this check each
# of them would run the whole page.
if __name__ == "__main__":
    import streamlit as st

    from views import common

    st.set_page_config(
        page_title="Portfolio Check-up", page_icon=":material/balance:", layout="wide"
    )

    page = st.navigation(
        [
            st.Page(
                "views/overview.py", title="Overview", icon=":material/dashboard:", default=True
            ),
            st.Page("views/holdings.py", title="My holdings", icon=":material/edit_note:"),
            st.Page("views/risk.py", title="Risk", icon=":material/warning:"),
            st.Page("views/rebalance.py", title="Rebalance", icon=":material/balance:"),
            st.Page("views/lab.py", title="Strategy lab", icon=":material/science:"),
        ]
    )
    st.logo("static/logo.svg", size="large")
    common.sidebar()
    # Long lines are hard to read on a wide screen.
    st.html("<style>.stMainBlockContainer {max-width: 1160px; padding-top: 3.5rem}</style>")
    page.run()
    st.caption(
        "For education only. Not investment advice. Past performance does not predict results."
    )
