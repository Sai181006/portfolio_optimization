"""Web API: uv run uvicorn portopt.api:app

Prices are fetched by ticker, or sent in the request so nothing is downloaded. The
check-up and rebalance endpoints call the same functions as the web app.

/rebalance and /backtest wait for the slow test. Their /jobs versions return an ID at once,
and GET /jobs/{id} returns the answer when it is ready.
"""

import datetime
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from portopt import (
    checkup,
    data,
    decision,
    estimators,
    exposure,
    jobs,
    optimize,
    portfolio,
    rates,
    report,
    telemetry,
)
from portopt import rebalance as trading
from portopt.holdings import MAX_HOLDINGS, Lot
from portopt.strategies import BASELINE, STRATEGIES

DISCLAIMER = "For education only. Not investment advice."
MAX_ASSETS = 30
MAX_DAYS = 10_000

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    telemetry.log_to_stderr()
    jobs.runner.warm_up()
    yield
    jobs.runner.close()


app = FastAPI(title="portopt", description=DISCLAIMER, lifespan=lifespan)


@app.middleware("http")
async def record(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Time every request and give it an ID that also appears in the logs."""
    name = telemetry.accept_id(request.headers.get("x-request-id"))
    token = telemetry.request_id.set(name)
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = name
        return response
    finally:
        seconds = time.perf_counter() - start
        # The pattern, not the address: an address can hold a job ID.
        route = getattr(request.scope.get("route"), "path", "unmatched")
        telemetry.request_seconds.labels(request.method, route, status).observe(seconds)
        fields = {
            "method": request.method,
            "route": route,
            "status": status,
            "ms": round(seconds * 1000, 1),
        }
        logger.info("request", extra={"fields": fields})
        telemetry.request_id.reset(token)


@app.exception_handler(jobs.Unavailable)
def unavailable(request: Request, error: jobs.Unavailable) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, 503, headers={"Retry-After": "30"})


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


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(telemetry.registry), media_type=CONTENT_TYPE_LATEST)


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


def backtest_work(request: BacktestRequest) -> jobs.Work:
    unknown = sorted(set(request.strategies) - set(STRATEGIES))
    if unknown:
        raise HTTPException(422, f"Unknown strategies: {', '.join(unknown)}")
    names = {BASELINE, *request.strategies} if request.strategies else set(STRATEGIES)
    chosen = tuple(name for name in STRATEGIES if name in names)
    if len(chosen) < 2:
        raise HTTPException(422, "Choose at least one strategy besides equal weight.")
    try:
        prices, origin = load(request)
        returns = data.calculate_returns(prices)
        rate = report.rate_series(returns.index, request.risk_free_rate)
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(422, str(error)) from error

    def reply(study: report.Study) -> dict:
        verdict = study.verdict.astype(object).where(study.verdict.notna(), None)
        return {
            "conclusion": study.conclusion,
            "metrics": study.metrics.to_dict(orient="index"),
            "verdict": verdict.to_dict(orient="index"),
            "data": origin,
            "note": DISCLAIMER,
        }

    work = report.work(returns, rate, chosen, request.window, request.cost_bps)
    return replace(work, finish=reply)


def finished(work: jobs.Work) -> dict:
    try:
        return jobs.runner.run(work)
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(422, str(error)) from error


def started(work: jobs.Work) -> dict:
    name = jobs.runner.submit(work)
    return {"id": name, "status": "working", "url": f"/jobs/{name}"}


@app.post("/backtest")
def run_backtest(request: BacktestRequest) -> dict:
    """Walk-forward results and the verdict against equal weight."""
    return finished(backtest_work(request))


@app.post("/backtest/jobs", status_code=202)
def start_backtest(request: BacktestRequest) -> dict:
    """The same as /backtest, without waiting."""
    return started(backtest_work(request))


@app.get("/jobs/{name}")
def read_job(name: str) -> dict:
    """Whether a job has finished, and its answer. Kept for up to 15 minutes."""
    try:
        progress = jobs.runner.look_up(name)
    except jobs.UnknownJob as error:
        raise HTTPException(404, "No such job. It may have expired.") from error
    reply = {"id": name, "status": progress.status}
    if progress.status == "done":
        return {**reply, "result": progress.result}
    return {**reply, "detail": progress.problem} if progress.problem else reply


class Holding(BaseModel):
    ticker: Annotated[str, Field(min_length=1, max_length=20)]
    quantity: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    average_cost: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    bought_on: datetime.date | None = None


class PortfolioRequest(BaseModel):
    holdings: Annotated[list[Holding], Field(min_length=1, max_length=4 * MAX_HOLDINGS)]
    currency: Literal["INR", "USD"] = "INR"
    benchmark: str | None = None
    start: datetime.date = datetime.date(2018, 1, 1)


class RebalanceRequest(PortfolioRequest):
    target: str = "Risk parity"
    new_money: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    sell: bool = True
    largest_holding: Annotated[float, Field(gt=0, le=1)] = 0.35


def held(request: PortfolioRequest) -> portfolio.Portfolio:
    lots = [
        Lot(h.ticker.strip().upper(), h.quantity, h.average_cost, h.bought_on)
        for h in request.holdings
    ]
    return portfolio.build(lots, request.currency, request.benchmark, request.start)


def described(found: portfolio.Portfolio) -> dict:
    return {
        "source": found.source,
        "last_date": found.today.isoformat(),
        "stale": found.stale,
        "notes": list(found.notes),
    }


@app.post("/checkup")
def check_portfolio(request: PortfolioRequest) -> dict:
    """What the holdings are worth, where their risk is, and what stands out."""
    try:
        found = held(request)
        table = found.positions()
        table["Risk share"] = exposure.risk_shares(found.returns, found.weights)
        findings = checkup.check(found)
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error
    return {
        "value": found.total,
        "currency": found.base,
        "yearly_return": found.yearly_return(),
        "holdings": table.astype(object).where(table.notna(), None).to_dict(orient="index"),
        "findings": [
            {"level": f.level.name.lower(), "title": f.title, "detail": f.detail} for f in findings
        ],
        "data": described(found),
        "note": DISCLAIMER,
    }


def rebalance_work(request: RebalanceRequest) -> jobs.Work:
    if request.target not in STRATEGIES:
        raise HTTPException(422, f"Unknown target. Choose from: {', '.join(STRATEGIES)}")
    india = request.currency == "INR"
    costs = trading.INDIA_COSTS if india else trading.Costs()
    rate = rates.default_rate(request.currency)[0]
    limit = request.largest_holding
    try:
        found = held(request)
        trades = trading.plan(
            found,
            decision.target_weights(found, request.target, rate, limit),
            request.new_money,
            request.sell,
            costs=costs,
            tax=trading.INDIA_TAX if india else None,
        )
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(422, str(error)) from error

    def reply(study: report.Study) -> dict:
        verdict = decision.judge(found, trades, study, request.target)
        listed = trades.trades.rename_axis("Ticker").reset_index()
        return {
            "worth_it": verdict.supported,
            "headline": verdict.headline,
            "reasons": list(verdict.reasons),
            "trades": listed.to_dict(orient="records"),
            "fees": trades.fees,
            "tax_estimate": trades.tax if india else None,
            "cash_left": trades.cash_left,
            "notes": list(trades.notes),
            "data": described(found),
            "note": DISCLAIMER,
        }

    return replace(decision.work(found, rate, limit, costs.buy_bps), finish=reply)


@app.post("/rebalance")
def rebalance_portfolio(request: RebalanceRequest) -> dict:
    """Trades toward a target, their cost, and whether the evidence supports them."""
    return finished(rebalance_work(request))


@app.post("/rebalance/jobs", status_code=202)
def start_rebalance(request: RebalanceRequest) -> dict:
    """The same as /rebalance, without waiting."""
    return started(rebalance_work(request))
