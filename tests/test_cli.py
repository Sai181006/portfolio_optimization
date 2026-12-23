from typer.testing import CliRunner

from portopt import sample
from portopt.cli import app

runner = CliRunner()


def test_run_works_offline(csv_file):
    result = runner.invoke(app, ["run", "--tickers", "ZED,ABC", "--csv", str(csv_file)])
    assert result.exit_code == 0, result.output
    assert result.output.index("ZED") < result.output.index("ABC")
    assert "CVaR" in result.output


def test_unknown_ticker_exits_with_error(csv_file):
    result = runner.invoke(app, ["run", "--tickers", "ZED,NOPE", "--csv", str(csv_file)])
    assert result.exit_code != 0


def test_backtest_works_offline(csv_file, tmp_path):
    args = ["backtest", "--tickers", "ZED,ABC,MID", "--csv", str(csv_file), "--window", "500"]
    result = runner.invoke(app, [*args, "--risk-free", "0.02", "--output", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert "equal weight" in result.output
    assert (tmp_path / "out" / "verdict.csv").exists()
    assert (tmp_path / "out" / "growth.png").exists()


def test_risk_works_offline(csv_file):
    args = ["risk", "--tickers", "ZED,ABC", "--csv", str(csv_file), "--risk-free", "0.02"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "student_t" in result.output
    assert "COVID crash" in result.output


def test_risk_rejects_unknown_strategy(csv_file):
    result = runner.invoke(app, ["risk", "--csv", str(csv_file), "--strategy", "magic"])
    assert result.exit_code != 0


def test_backtest_extras_work_offline(csv_file, monkeypatch):
    def offline():
        raise OSError("offline")

    monkeypatch.setattr("portopt.factors.load_factors", offline)
    monkeypatch.delenv("PORTOPT_LLM_URL", raising=False)
    args = ["backtest", "--tickers", "ZED,ABC", "--csv", str(csv_file), "--risk-free", "0.02"]
    result = runner.invoke(app, [*args, "--factors", "--explain", "--ml", "--cpcv"])
    assert result.exit_code == 0, result.output
    assert "ML ridge" in result.output
    assert "Factor data unavailable" in result.output
    assert "Summary (rules)" in result.output
    assert "Paths ahead" in result.output


def test_run_accepts_views(csv_file):
    args = ["run", "--tickers", "ZED,ABC", "--csv", str(csv_file), "--risk-free", "0.02"]
    result = runner.invoke(
        app, [*args, "--returns", "black_litterman", "--view", "ZED=0.9", "--view", "ABC=0.0"]
    )
    assert result.exit_code == 0, result.output
    assert "100.00%" in result.output
    assert runner.invoke(app, [*args, "--view", "ZED=0.9"]).exit_code != 0


def test_checkup(tmp_path, monkeypatch):
    monkeypatch.setattr("portopt.data.fetch_prices", sample.demo_fetch)
    path = tmp_path / "holdings.csv"
    path.write_text("Symbol,Qty,Avg price\nSOFTCO,500,300\nGOLDFUND,100,250\n")
    args = ["checkup", str(path), "--currency", "usd", "--benchmark", "INDEX"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Value: $" in result.output
    assert "of your money is in SOFTCO" in result.output
    path.write_text("nothing useful")
    assert runner.invoke(app, args).exit_code != 0
