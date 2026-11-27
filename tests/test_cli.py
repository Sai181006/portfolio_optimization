from typer.testing import CliRunner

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
