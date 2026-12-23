"""Synthetic prices so the app can be explored without a data connection."""

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from portopt.data import PriceData
from portopt.holdings import Lot


def sample_prices(days: int = 1800, seed: int = 11) -> pd.DataFrame:
    """Random correlated prices for four made-up assets. Not market data."""
    rng = np.random.default_rng(seed)
    names = ["GROWTH", "VALUE", "BONDS", "GOLD"]
    vols = np.array([0.014, 0.011, 0.004, 0.009])
    means = np.array([0.0006, 0.0004, 0.0001, 0.0002])
    corr = np.array(
        [
            [1.0, 0.7, -0.2, 0.0],
            [0.7, 1.0, -0.1, 0.1],
            [-0.2, -0.1, 1.0, 0.2],
            [0.0, 0.1, 0.2, 1.0],
        ]
    )
    returns = rng.multivariate_normal(means, corr * np.outer(vols, vols), size=days)
    index = pd.bdate_range(end="2025-12-31", periods=days)
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index, columns=names)


DEMO_MARKET = "INDEX"
# Yearly drift, sensitivity to the market, sector group and own volatility (yearly).
DEMO_ASSETS: dict[str, tuple[float, float, str, float]] = {
    "SOFTCO": (0.17, 1.15, "tech", 0.10),
    "CLOUDCO": (0.16, 1.25, "tech", 0.13),
    "BANKCO": (0.12, 1.10, "bank", 0.15),
    "LENDCO": (0.08, 1.30, "bank", 0.22),
    "PHARMACO": (0.11, 0.60, "health", 0.20),
    "GRIDCO": (0.10, 0.70, "power", 0.18),
    "GOLDFUND": (0.09, -0.05, "gold", 0.13),
}


def demo_prices() -> pd.DataFrame:
    """Random prices for made-up companies and a made-up index, ending yesterday."""
    end = pd.Timestamp.today().normalize() - pd.offsets.BDay(1)
    index = pd.bdate_range("2020-01-01", end)
    # Drawn for a fixed length so that past prices do not change from day to day.
    rng = np.random.default_rng(5)
    size, day = 10_000, np.sqrt(252)
    market = 0.11 / 252 + 0.16 / day * rng.standard_t(5, size) / np.sqrt(5 / 3)
    groups = {name: rng.standard_normal(size) for name in ("tech", "bank")}
    prices = {DEMO_MARKET: 100 * np.cumprod(1 + market)[: len(index)]}
    for name, (drift, beta, group, own) in DEMO_ASSETS.items():
        shared = 0.20 / day * groups[group] if group in groups else 0.0
        noise = own / day * rng.standard_normal(size)
        moves = (drift - beta * 0.11) / 252 + beta * market + shared + noise
        prices[name] = 100 * np.cumprod(1 + moves)[: len(index)]
    return pd.DataFrame(prices, index=index).round(2)


def demo_fetch(tickers: Sequence[str], start: str, end: str) -> PriceData:
    prices = demo_prices()[list(tickers)]
    prices = prices[(prices.index >= start) & (prices.index < end)]
    return PriceData(prices, "Made-up demo prices", datetime.now(UTC))


def demo_lots() -> list[Lot]:
    """A portfolio with the usual problems: two similar tech shares and one losing bet."""
    prices = demo_prices()
    plan = [
        ("SOFTCO", 260_000, 900),
        ("SOFTCO", 90_000, 345),
        ("CLOUDCO", 190_000, 500),
        ("BANKCO", 110_000, 800),
        ("LENDCO", 90_000, 420),
        ("PHARMACO", 60_000, 200),
        ("GRIDCO", 50_000, 650),
        ("GOLDFUND", 40_000, 700),
    ]
    lots = []
    for name, value, days_ago in plan:
        day = prices.index[prices.index <= prices.index[-1] - pd.Timedelta(days=days_ago)][-1]
        quantity = float(round(value / prices[name].iloc[-1]))
        lots.append(Lot(name, quantity, float(prices.loc[day, name]), day.date()))
    return lots


# Real shares and funds, so anyone can try real prices without owning any.
PAPER = [
    ("INFY.NS", 100_000, 1100),
    ("HDFCBANK.NS", 100_000, 1100),
    ("RELIANCE.NS", 80_000, 800),
    ("ITC.NS", 60_000, 500),
    ("GOLDBEES.NS", 60_000, 300),
    ("INFY.NS", 40_000, 200),
]


def paper_lots(
    fetch: Callable[[Sequence[str], str, str], PriceData], start: date = date(2018, 1, 1)
) -> list[Lot]:
    """Pretend purchases at the real prices of those days."""
    today = date.today()
    tickers = list(dict.fromkeys(name for name, _, _ in PAPER))
    # The same range as portfolio.build() uses, so prices are downloaded once.
    prices = fetch(tickers, start.isoformat(), today.isoformat()).prices
    lots = []
    for name, rupees, days_ago in PAPER:
        day = prices.index[prices.index <= pd.Timestamp(today) - pd.Timedelta(days=days_ago)][-1]
        price = float(prices.loc[day, name])
        lots.append(Lot(name, float(rupees // price), round(price, 2), day.date()))
    return lots
