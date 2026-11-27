from pathlib import Path

from streamlit.testing.v1 import AppTest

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
