from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from portopt import data, sources

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def start_app():
    return AppTest.from_file(APP, default_timeout=180).run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_full_flow_on_sample_data():
    app = start_app()
    app.sidebar.radio[0].set_value("Sample data (synthetic)")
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
    app = start_app()
    app.sidebar.radio[0].set_value("Upload CSV")
    button(app, "Run analysis").click().run()
    assert "CSV" in app.error[0].value


def test_black_litterman_views():
    app = start_app()
    app.sidebar.radio[0].set_value("Sample data (synthetic)")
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

    app = start_app()
    button(app, "Run analysis").click().run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 4
    assert "Live prices are unavailable" in app.warning[0].value
    assert any(c.value.startswith("Prices: Yahoo Finance") for c in app.caption)
