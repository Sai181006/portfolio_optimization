"""Command line interface."""

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from portopt import data, optimize, risk

app = typer.Typer(add_completion=False, help="Portfolio optimization and risk analysis.")

DISCLAIMER = "For education only. Not investment advice."
TODAY = date.today().isoformat()

Tickers = Annotated[str, typer.Option(help="Comma separated tickers.")]
Start = Annotated[str, typer.Option(help="Start date, YYYY-MM-DD.")]
End = Annotated[str, typer.Option(help="End date, YYYY-MM-DD.")]
Csv = Annotated[Path | None, typer.Option(help="Read prices from a CSV file instead.")]


def load(tickers: str, start: str, end: str, csv: Path | None) -> pd.DataFrame:
    try:
        names = data.parse_tickers(tickers)
        if csv:
            return data.load_csv(csv, names)
        return data.get_prices(names, start, end)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")


@app.command()
def run(
    tickers: Tickers = "AAPL,GOOG,MSFT",
    start: Start = "2020-01-01",
    end: End = TODAY,
    csv: Csv = None,
    investment: Annotated[float, typer.Option(min=1.0)] = 100_000,
    risk_free: Annotated[float, typer.Option(help="Annual rate, e.g. 0.04.")] = 0.04,
) -> None:
    """Find the maximum Sharpe portfolio and its one year risk."""
    returns = data.calculate_returns(load(tickers, start, end, csv))
    mu = optimize.mean_returns(returns)
    cov = optimize.covariance_matrix(returns)
    weights = optimize.max_sharpe(mu, cov, risk_free)
    ret = optimize.portfolio_return(weights, mu)
    vol = optimize.portfolio_volatility(weights, cov)
    paths = risk.simulate_gbm(investment, ret, vol)

    for ticker, weight in weights.items():
        typer.echo(f"{ticker:<8}{weight:>8.2%}")
    typer.echo(f"Annual return (historical): {ret:.2%}")
    typer.echo(f"Volatility:                 {vol:.2%}")
    typer.echo(f"95% VaR (1 year):           {risk.value_at_risk(paths):,.2f}")
    typer.echo(f"95% CVaR (1 year):          {risk.conditional_value_at_risk(paths):,.2f}")
    typer.echo(DISCLAIMER)
