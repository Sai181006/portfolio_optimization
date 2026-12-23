from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from portopt import charts, data, sources
from portopt.holdings import Lot

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def start_app():
    return AppTest.from_file(APP, default_timeout=180).run()


def open_page(name):
    return start_app().switch_page(f"views/{name}.py").run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def data_source(app):
    return next(r for r in app.radio if r.label == "Data")


def test_full_flow_on_sample_data():
    app = open_page("lab")
    data_source(app).set_value("Sample data (synthetic)")
    button(app, "Run analysis").click().run()
    assert not app.exception
    assert not app.error
    assert [t.label for t in app.tabs] == ["Allocation", "Frontier", "Backtest", "Risk"]

    button(app, "Run backtest").click().run()
    button(app, "Check forecast accuracy").click().run()
    assert not app.exception
    assert not app.error
    assert "equal weight" in app.success[0].value


def test_missing_upload_shows_error():
    app = open_page("lab")
    data_source(app).set_value("Upload CSV")
    button(app, "Run analysis").click().run()
    assert "CSV" in app.error[0].value


def test_black_litterman_views():
    app = open_page("lab")
    data_source(app).set_value("Sample data (synthetic)")
    next(s for s in app.selectbox if s.label == "Expected returns").set_value("black_litterman")

    def views():
        return next(t for t in app.text_input if t.label.startswith("Views"))

    views().set_value("GOLD=0.4")
    button(app, "Run analysis").click().run()
    assert not app.error and not app.exception
    views().set_value("NOPE=0.4")
    button(app, "Run analysis").click().run()
    assert "NOPE" in app.error[0].value


def test_app_still_works_with_yahoo_switched_off(monkeypatch, tmp_path):
    def down(tickers, start, end):
        raise sources.SourceDown("YFRateLimitError")

    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    monkeypatch.delenv("PORTOPT_SOURCES", raising=False)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(sources.SOURCES, "yahoo", sources.Source("Yahoo Finance", down))
    names = ["AAPL", "GOOG", "MSFT", "JNJ", "XOM", "TLT"]
    index = pd.bdate_range(end=date.today() - timedelta(days=4), periods=1500)
    steps = np.random.default_rng(5).normal(0.0004, 0.01, (len(index), len(names)))
    saved = pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), index=index, columns=names)
    data._save(saved, names, "2018-01-01", str(date.today() - timedelta(days=3)), "Yahoo Finance")

    app = open_page("lab")
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 4
    assert "Live prices are unavailable" in app.warning[0].value
    assert any(c.value.startswith("Prices: Yahoo Finance") for c in app.caption)


def test_overview_opens_on_the_demo():
    app = start_app()
    assert not app.exception and not app.error
    assert "Your holdings are worth ₹" in app.title[0].value
    assert [m.label for m in app.metric][1:3] == ["Gain", "Yearly return"]
    assert "made-up" in app.info[0].value
    assert any("nearly the same bet" in m.value for m in app.markdown)


def test_risk_page_reacts_to_the_slider():
    app = open_page("risk")
    before = [m.value for m in app.markdown if "of the portfolio" in m.value]
    app.slider[0].set_value(-50).run()
    after = [m.value for m in app.markdown if "of the portfolio" in m.value]
    assert not app.exception and before != after


def test_rebalance_page():
    app = open_page("rebalance")
    assert not app.exception and not app.error
    assert any("lowers risk" in m.value for m in app.markdown)
    next(r for r in app.radio if r.label == "How").set_value("Only invest new money").run()
    assert not app.exception and not app.error
    assert next(m for m in app.metric if m.label == "Tax estimate").value == "₹0"
    next(s for s in app.selectbox if s.label == "Aim for").set_value("My own percentages").run()
    assert not app.exception and not app.error


def test_holdings_page_and_bad_ticker(monkeypatch, tmp_path):
    def unknown(tickers, start, end):
        raise sources.UnknownTickers(tickers)

    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(sources.SOURCES, "yahoo", sources.Source("Yahoo Finance", unknown))
    app = open_page("holdings")
    assert not app.exception and not app.error
    app.session_state["lots"] = (Lot("NOPE.NS", 1),)
    app.switch_page("views/overview.py").run()
    assert not app.exception
    assert "NOPE.NS" in app.error[0].value


def test_lab_refuses_mixed_currencies():
    app = open_page("lab")
    next(t for t in app.text_input if t.label.startswith("Tickers")).set_value("AAPL,INFY.NS")
    button(app, "Run analysis").click().run()
    assert "different currencies" in app.error[0].value


def test_pretend_portfolio(monkeypatch):
    def fetch(tickers, start, end):
        index = pd.bdate_range("2018-01-01", date.today() - timedelta(days=1))
        steps = np.random.default_rng(3).normal(0.0004, 0.01, (len(index), len(tickers)))
        prices = pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), index=index, columns=tickers)
        return data.PriceData(prices, "Test source", datetime.now(UTC))

    monkeypatch.setattr(data, "fetch_prices", fetch)
    app = open_page("holdings")
    button(app, "Load the pretend portfolio").click().run()
    assert not app.exception and not app.error
    assert any("pretend portfolio with real prices" in c.value for c in app.caption)
    assert next(m for m in app.metric if m.label == "Yearly return").value != "-"


def test_zerodha_is_hidden_until_set_up():
    app = open_page("holdings")
    assert not any("Zerodha" in c.value for c in app.caption)


def test_evidence_chart_shows_both_sides_of_doing_nothing():
    for low, high in ((0.1, 0.9), (-0.9, -0.1), (-0.4, 0.5)):
        table = pd.DataFrame(
            {"Sharpe difference": [(low + high) / 2], "Low 95%": [low], "High 95%": [high]},
            index=["Target"],
        )
        left, right = charts.evidence_chart(table, "Target").layout.xaxis.range
        assert left < min(low, 0) and right > max(high, 0)
