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
