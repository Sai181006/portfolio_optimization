"""A plain-English health check: fixed, explainable rules over a portfolio."""

from dataclasses import dataclass, fields
from enum import IntEnum

import numpy as np

from portopt import exposure, metrics
from portopt.currency import money
from portopt.portfolio import Portfolio


class Level(IntEnum):
    GOOD = 0
    INFO = 1
    WATCH = 2
    ACT = 3


@dataclass(frozen=True)
class Finding:
    level: Level
    title: str
    detail: str


@dataclass(frozen=True)
class Limits:
    """Rules of thumb, not laws. Each one can be changed."""

    largest_holding: float = 0.25  # share of the money in one holding
    risk_share: float = 0.35  # share of the risk from one holding
    correlation: float = 0.75  # daily moves this alike count as "the same bet"
    beta: float = 1.2  # moves per 1% market move
    fall: float = 0.25  # drop from peak for the current mix
    calm: float = 1.5  # recent volatility against normal
    tax_days: int = 45  # days before a lot becomes long term


def check(portfolio: Portfolio, limits: Limits | None = None) -> list[Finding]:
    """Findings, most serious first."""
    limits = limits or Limits()
    found = [
        *_size(portfolio, limits),
        *_risk(portfolio, limits),
        *_overlap(portfolio, limits),
        *_market(portfolio, limits),
        *_falls(portfolio, limits),
        *_tax(portfolio, limits),
        *_history(portfolio),
    ]
    if not any(item.level >= Level.WATCH for item in found):
        found.append(
            Finding(
                Level.GOOD,
                "Nothing stands out",
                f"All {len(fields(limits)) - 1} portfolio limits are met.",
            )
        )
    return sorted(found, key=lambda item: -item.level)


def _size(p: Portfolio, limits: Limits) -> list[Finding]:
    big = p.weights[p.weights > limits.largest_holding].sort_values(ascending=False)
    return [
        Finding(
            Level.ACT if weight > 1.6 * limits.largest_holding else Level.WATCH,
            f"{weight:.0%} of your money is in {ticker}",
            f"If {ticker} halved, you would lose {weight / 2:.0%} of the portfolio. "
            f"The limit used here is {limits.largest_holding:.0%}.",
        )
        for ticker, weight in big.items()
    ]


def _risk(p: Portfolio, limits: Limits) -> list[Finding]:
    if len(p.weights) < 2:
        return []
    shares = exposure.risk_shares(p.returns, p.weights)
    out = []
    for ticker, share in shares.sort_values(ascending=False).items():
        weight = p.weights[ticker]
        if share > limits.risk_share and share > 1.15 * weight:
            out.append(
                Finding(
                    Level.WATCH,
                    f"{ticker} causes {share:.0%} of your risk",
                    f"It is only {weight:.0%} of your money. Trimming it lowers risk faster "
                    "than trimming anything else.",
                )
            )
    return out[:1]


def _overlap(p: Portfolio, limits: Limits) -> list[Finding]:
    out = []
    for a, b, link in exposure.close_pairs(p.returns, limits.correlation):
        together = p.weights[a] + p.weights[b]
        if min(p.weights[a], p.weights[b]) < 0.05:
            continue
        out.append(
            Finding(
                Level.WATCH,
                f"{a} and {b} are nearly the same bet",
                f"Their daily moves have a correlation of {link:.2f}, and together they are "
                f"{together:.0%} of your money. Holding both adds little protection.",
            )
        )
    return out[:3]


def _market(p: Portfolio, limits: Limits) -> list[Finding]:
    market = p.benchmark_returns
    if market is None:
        return []
    try:
        beta = float(exposure.betas(p.returns, market) @ p.weights)
    except ValueError:
        return []
    if beta <= limits.beta:
        return []
    return [
        Finding(
            Level.WATCH,
            "You fall harder than the market",
            f"When {p.benchmark_name} moved 1%, these holdings moved {beta:.2f}% on average.",
        )
    ]


def _falls(p: Portfolio, limits: Limits) -> list[Finding]:
    out = []
    path = p.history.pct_change().dropna()
    falls = metrics.drawdown(path)
    worst = float(falls.min())
    if worst < -limits.fall:
        out.append(
            Finding(
                Level.INFO,
                f"This mix has fallen {-worst:.0%} before",
                f"The low point was {falls.idxmin():%B %Y}. On today's value that is a loss "
                f"of about {money(-worst * p.total, p.base)}. Would you have held on?",
            )
        )
    if len(path) > 315:
        recent, normal = path.iloc[-63:].std(), path.std()
        if recent > limits.calm * normal:
            out.append(
                Finding(
                    Level.WATCH,
                    "The last three months were unusually rough",
                    f"Yearly volatility was {recent * np.sqrt(252):.0%}, against "
                    f"{normal * np.sqrt(252):.0%} normally. Risk figures based on the whole "
                    "period may be too low.",
                )
            )
    return out


def _tax(p: Portfolio, limits: Limits) -> list[Finding]:
    """Lots that soon pass twelve months, when Indian tax on listed shares drops."""
    out = []
    for lot in p.lots:
        if p.currencies[lot.ticker] != "INR" or lot.bought is None:
            continue
        cost = p.unit_cost(lot)
        gain = float(p.last_prices[lot.ticker]) - cost if cost is not None else 0.0
        days = (lot.anniversary - p.today).days + 1
        if gain > 0 and 0 < days <= limits.tax_days:
            out.append(
                Finding(
                    Level.INFO,
                    f"{lot.ticker}: lower tax in {days} days",
                    f"The {lot.quantity:g} shares bought on {lot.bought:%d %b %Y} become long "
                    "term then. If you plan to sell them at a gain, waiting may cut the tax.",
                )
            )
    return out


def _history(p: Portfolio) -> list[Finding]:
    days = len(p.returns)
    if days >= 504:
        return []
    return [
        Finding(
            Level.INFO,
            "Short history",
            f"All your holdings traded together for only {days} days. Treat the risk figures "
            "as rough.",
        )
    ]
