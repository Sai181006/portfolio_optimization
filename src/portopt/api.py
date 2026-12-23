"""Web API: uv run uvicorn portopt.api:app

Prices are fetched by ticker, or sent in the request so nothing is downloaded.
"""

import datetime
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from portopt import data, estimators, optimize, report
from portopt.strategies import BASELINE, STRATEGIES

DISCLAIMER = "For education only. Not investment advice."
MAX_ASSETS = 30
MAX_DAYS = 10_000

app = FastAPI(title="portopt", description=DISCLAIMER)


Price = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Prices(BaseModel):
    dates: Annotated[list[datetime.date], Field(max_length=MAX_DAYS)]
    assets: Annotated[dict[str, list[Price]], Field(min_length=2, max_length=MAX_ASSETS)]


class MarketRequest(BaseModel):
    tickers: Annotated[list[str], Field(max_length=MAX_ASSETS)] = []
    start: datetime.date = datetime.date(2018, 1, 1)
    end: datetime.date = Field(default_factory=datetime.date.today)
    prices: Prices | None = None
    risk_free_rate: Annotated[float, Field(ge=0, le=0.2)] = 0.04


class OptimizeRequest(MarketRequest):
    returns_method: Literal["historical", "bayes_stein", "equilibrium", "black_litterman"] = (
        "bayes_stein"
    )
    covariance: Literal["sample", "ledoit_wolf", "oas"] = "ledoit_wolf"
    max_weight: Annotated[float, Field(gt=0, le=1)] = 1.0
    views: dict[str, float] = {}


class BacktestRequest(MarketRequest):
    strategies: list[str] = []
    window: Annotated[int, Field(ge=60, le=2520)] = 504
    cost_bps: Annotated[float, Field(ge=0, le=500)] = 10.0


def load(request: MarketRequest) -> tuple[pd.DataFrame, dict]:
    """Prices, and a description of where they came from."""
    if request.prices is None:
        names = data.parse_tickers(",".join(request.tickers))
        found = data.fetch_prices(names, request.start.isoformat(), request.end.isoformat())
        return found.prices, {
            "source": found.source,
            "last_date": found.last_date.isoformat(),
            "stale": found.stale,
            "notes": list(found.notes),
        }
    sent = request.prices
    if any(len(values) != len(sent.dates) for values in sent.assets.values()):
        raise ValueError("Every asset needs one price per date.")
    if len(set(sent.dates)) != len(sent.dates):
        raise ValueError("Dates must be unique.")
    frame = pd.DataFrame(sent.assets, index=pd.to_datetime(sent.dates))
    frame.columns = pd.Index([name.strip().upper() for name in frame.columns])
    prices = data.clean_prices(frame, list(frame.columns))
    return prices, {
        "source": "request",
        "last_date": prices.index[-1].date().isoformat(),
        "stale": False,
        "notes": [],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/optimize")
def optimize_portfolio(request: OptimizeRequest) -> dict:
    """Maximum Sharpe weights fitted to the whole price history."""
    try:
        prices, origin = load(request)
        returns = data.calculate_returns(prices)
        mu, cov = estimators.estimate(
            returns,
            request.returns_method,
            request.covariance,
            request.risk_free_rate,
            {name.upper(): value for name, value in request.views.items()},
        )
        weights = optimize.max_sharpe(
            mu, cov, request.risk_free_rate, max_weight=request.max_weight
        )
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(422, str(error)) from error
    return {
        "weights": weights.to_dict(),
        "expected_return": optimize.portfolio_return(weights, mu),
        "volatility": optimize.portfolio_volatility(weights, cov),
        "data": origin,
        "note": f"Fitted on past data. {DISCLAIMER}",
    }


@app.post("/backtest")
def run_backtest(request: BacktestRequest) -> dict:
    """Walk-forward results and the verdict against equal weight."""
    unknown = sorted(set(request.strategies) - set(STRATEGIES))
    if unknown:
        raise HTTPException(422, f"Unknown strategies: {', '.join(unknown)}")
    names = {BASELINE, *request.strategies} if request.strategies else set(STRATEGIES)
    chosen = {name: rule for name, rule in STRATEGIES.items() if name in names}
    if len(chosen) < 2:
        raise HTTPException(422, "Choose at least one strategy besides equal weight.")
    try:
        prices, origin = load(request)
        returns = data.calculate_returns(prices)
        rate = report.rate_series(returns.index, request.risk_free_rate)
        study = report.run_study(
            returns, rate, chosen, window=request.window, cost_bps=request.cost_bps
        )
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(422, str(error)) from error
    verdict = study.verdict.astype(object).where(study.verdict.notna(), None)
    return {
        "conclusion": study.conclusion,
        "metrics": study.metrics.to_dict(orient="index"),
        "verdict": verdict.to_dict(orient="index"),
        "data": origin,
        "note": DISCLAIMER,
    }
