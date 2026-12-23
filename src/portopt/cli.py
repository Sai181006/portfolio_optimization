"""Command line interface."""

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from portopt import (
    checkup,
    cpcv,
    data,
    estimators,
    explain,
    factors,
    forecast,
    holdings,
    optimize,
    portfolio,
    rates,
    report,
    risk,
    scenarios,
    var_backtest,
)
from portopt.currency import money
from portopt.strategies import STRATEGIES

app = typer.Typer(add_completion=False, help="Portfolio optimization and risk analysis.")

DISCLAIMER = "For education only. Not investment advice."
TODAY = date.today().isoformat()

Tickers = Annotated[str, typer.Option(help="Comma separated tickers.")]
Start = Annotated[str, typer.Option(help="Start date, YYYY-MM-DD.")]
End = Annotated[str, typer.Option(help="End date, YYYY-MM-DD.")]
Csv = Annotated[Path | None, typer.Option(help="Read prices from a CSV file instead.")]
RiskFree = Annotated[
    float | None, typer.Option(help="Annual rate such as 0.04. Default: latest T-bill.")
]
MaxWeight = Annotated[float, typer.Option(help="Largest weight allowed per asset.")]


def load(tickers: str, start: str, end: str, csv: Path | None) -> pd.DataFrame:
    try:
        names = data.parse_tickers(tickers)
        if csv:
            return data.load_csv(csv, names)
        found = data.fetch_prices(names, start, end)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Prices: {found.summary}")
    for note in found.notes:
        typer.echo(f"Note: {note}")
    return found.prices


def resolve_rate(value: float | None) -> float:
    if value is not None:
        return value
    rate, source = rates.latest_rate()
    typer.echo(f"Risk-free rate: {rate:.2%} ({source})")
    return rate


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(message)s")


@app.command("checkup")
def checkup_command(
    file: Annotated[Path, typer.Argument(help="CSV with ticker, quantity, cost and date.")],
    currency: Annotated[str, typer.Option(help="INR or USD.")] = "INR",
    suffix: Annotated[str, typer.Option(help="Added to bare tickers, such as .NS.")] = "",
    benchmark: Annotated[str | None, typer.Option(help="Ticker to compare with.")] = None,
) -> None:
    """Value your holdings and point out what stands out."""
    base = currency.upper()
    if base not in portfolio.BENCHMARKS:
        raise typer.BadParameter(f"Currency must be one of: {', '.join(portfolio.BENCHMARKS)}")
    try:
        lots = holdings.read_csv(file.read_bytes(), suffix)
        found = portfolio.build(lots, base, benchmark)
        findings = checkup.check(found)
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"Prices: {found.source}")
    for note in found.notes:
        typer.echo(f"Note: {note}")
    typer.echo(f"Value: {money(found.total, base)}")
    for finding in findings:
        typer.echo(f"\n[{finding.level.name}] {finding.title}\n  {finding.detail}")
    typer.echo(f"\n{DISCLAIMER}")


@app.command("check-data")
def check_data(
    tickers: Tickers = "SPY,TLT,GLD,VNQ", start: Start = "2018-01-01", end: End = TODAY
) -> None:
    """Compare daily returns from two price sources."""
    try:
        table = data.compare_sources(data.parse_tickers(tickers), start, end)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    shown = table.assign(
        agree=table["agree"].map("{:.2%}".format),
        largest_difference=table["largest_difference"].map("{:.2%}".format),
    )
    typer.echo(shown.to_string())


@app.command()
def run(
    tickers: Tickers = "AAPL,GOOG,MSFT",
    start: Start = "2020-01-01",
    end: End = TODAY,
    csv: Csv = None,
    investment: Annotated[float, typer.Option(min=1.0)] = 100_000,
    risk_free: RiskFree = None,
    returns_method: Annotated[
        str, typer.Option("--returns", help=", ".join(estimators.RETURNS))
    ] = "bayes_stein",
    covariance: Annotated[str, typer.Option(help=", ".join(estimators.COVARIANCE))] = (
        "ledoit_wolf"
    ),
    max_weight: MaxWeight = 1.0,
    view: Annotated[
        list[str] | None,
        typer.Option(help="Black-Litterman view such as AAPL=0.12. Repeatable."),
    ] = None,
) -> None:
    """Find the maximum Sharpe portfolio and its one year risk."""
    returns = data.calculate_returns(load(tickers, start, end, csv))
    rate = resolve_rate(risk_free)
    try:
        views = estimators.parse_views(view or [])
        mu, cov = estimators.estimate(returns, returns_method, covariance, rate, views)
        weights = optimize.max_sharpe(mu, cov, rate, max_weight=max_weight)
    except (ValueError, RuntimeError) as error:
        raise typer.BadParameter(str(error)) from error

    ret = optimize.portfolio_return(weights, mu)
    vol = optimize.portfolio_volatility(weights, cov)
    paths = risk.simulate_gbm(investment, ret, vol)

    for ticker, weight in weights.items():
        typer.echo(f"{ticker:<8}{weight:>8.2%}")
    typer.echo(f"Expected annual return: {ret:.2%}")
    typer.echo(f"Volatility:             {vol:.2%}")
    typer.echo(f"Sharpe ratio:           {(ret - rate) / vol:.2f}")
    typer.echo(f"95% VaR (1 year):       {risk.value_at_risk(paths):,.2f}")
    typer.echo(f"95% CVaR (1 year):      {risk.conditional_value_at_risk(paths):,.2f}")
    typer.echo(DISCLAIMER)


@app.command(name="backtest")
def backtest_command(
    tickers: Tickers = "SPY,EFA,EEM,TLT,IEF,GLD,VNQ,DBC",
    start: Start = "2010-01-01",
    end: End = TODAY,
    csv: Csv = None,
    window: Annotated[int, typer.Option(min=60, help="Days used to estimate.")] = 504,
    frequency: Annotated[str, typer.Option(help="M monthly, Q quarterly.")] = "M",
    cost_bps: Annotated[float, typer.Option(min=0, help="Trading cost.")] = 10.0,
    risk_free: RiskFree = None,
    output: Annotated[Path | None, typer.Option(help="Folder for CSV and plots.")] = None,
    show_factors: Annotated[
        bool, typer.Option("--factors", help="Add Fama-French factor exposures.")
    ] = False,
    summary: Annotated[bool, typer.Option("--explain", help="Add a plain summary.")] = False,
    ml: Annotated[bool, typer.Option("--ml", help="Include ML forecast strategies.")] = False,
    show_paths: Annotated[
        bool, typer.Option("--cpcv", help="Add combinatorial purged cross-validation.")
    ] = False,
) -> None:
    """Test every strategy out of sample and judge it against equal weight."""
    returns = data.calculate_returns(load(tickers, start, end, csv))
    chosen = dict(STRATEGIES)
    if ml:
        chosen |= {name: forecast.ml_strategy(model) for name, model in forecast.MODELS.items()}
        window = max(window, 756)
    try:
        series = report.rate_series(returns.index, risk_free)
        study = report.run_study(
            returns, series, chosen, window=window, frequency=frequency, cost_bps=cost_bps
        )
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error

    typer.echo(report.format_table(study.metrics).to_string())
    typer.echo("")
    typer.echo(report.format_table(study.verdict).to_string())
    typer.echo(f"\n{study.conclusion}")
    if show_factors:
        try:
            exposures = factors.attribution(study.results, factors.load_factors())
        except (ValueError, OSError) as error:
            typer.echo(f"Factor data unavailable: {error}")
        else:
            typer.echo("\nFactor exposures")
            typer.echo(exposures.to_string(float_format="{:.2f}".format))
    if show_paths:
        try:
            paths = cpcv.evaluate(returns, chosen, rates=series)
        except (ValueError, RuntimeError) as error:
            typer.echo(f"Cross-validation unavailable: {error}")
        else:
            typer.echo("\nCross-validation paths (no trading costs)")
            typer.echo(paths.to_string(float_format="{:.2f}".format))
    if summary:
        text, source = explain.summarize(study.metrics, study.verdict, study.conclusion)
        typer.echo(f"\nSummary ({source}):\n{text}")
    if output:
        report.save(study, output)
        typer.echo(f"Saved results to {output}")
    typer.echo(DISCLAIMER)


@app.command(name="risk")
def risk_command(
    tickers: Tickers = "SPY,EFA,EEM,TLT,IEF,GLD,VNQ,DBC",
    start: Start = "2010-01-01",
    end: End = TODAY,
    csv: Csv = None,
    strategy: Annotated[str, typer.Option(help=", ".join(STRATEGIES))] = "Equal weight",
    investment: Annotated[float, typer.Option(min=1.0)] = 100_000,
    risk_free: RiskFree = None,
) -> None:
    """Compare risk models, check their accuracy and replay past crises."""
    if strategy not in STRATEGIES:
        raise typer.BadParameter(f"Strategy must be one of: {', '.join(STRATEGIES)}")
    returns = data.calculate_returns(load(tickers, start, end, csv))
    rate = resolve_rate(risk_free)
    try:
        weights = STRATEGIES[strategy](returns, rate)
        outlook = report.risk_table(returns, weights, investment)
        series = scenarios.portfolio_series(returns, weights)
        accuracy = var_backtest.evaluate(series)
    except (ValueError, RuntimeError) as error:
        raise typer.BadParameter(str(error)) from error

    typer.echo(f"\nOne year outlook for {investment:,.0f} ({strategy})")
    typer.echo(outlook.to_string(float_format="{:,.0f}".format))
    typer.echo("\nOne day 95% VaR accuracy")
    typer.echo(report.format_table(accuracy).to_string())
    stress = scenarios.stress_test(returns, weights)
    if not stress.empty:
        typer.echo("\nStress periods")
        typer.echo(stress.map("{:.1%}".format).to_string())
    typer.echo(DISCLAIMER)
