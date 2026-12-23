"""Put every price in one currency, so holdings from different markets can be added up."""

from collections.abc import Iterable

import pandas as pd

SUFFIXES = {
    **{"NS": "INR", "BO": "INR", "DE": "EUR", "PA": "EUR", "AS": "EUR", "MI": "EUR"},
    **{"SI": "SGD", "KL": "MYR", "HK": "HKD", "T": "JPY", "TO": "CAD", "AX": "AUD"},
}
INDEXES = {"^NSEI": "INR", "^BSESN": "INR", "^GSPC": "USD", "^IXIC": "USD"}
SYMBOLS = {"INR": "₹", "USD": "$"}


def currency_of(ticker: str) -> str:
    """Trading currency, from the exchange suffix. No suffix means a US listing."""
    if ticker in INDEXES:
        return INDEXES[ticker]
    name, dot, suffix = ticker.rpartition(".")
    if not dot:
        return "USD"
    if suffix not in SUFFIXES:
        # London (.L) quotes some shares in pence and others in pounds or dollars.
        raise ValueError(
            f"{ticker}: exchange '.{suffix}' is not supported. "
            f"Write US share classes with a dash, such as BRK-B."
        )
    return SUFFIXES[suffix]


def pair(currency: str, base: str) -> str:
    """Yahoo's name for the price of one unit of a currency in the base currency."""
    return f"{currency}{base}=X"


def pairs_needed(currencies: Iterable[str], base: str) -> list[str]:
    return [pair(name, base) for name in sorted(set(currencies) - {base})]


def rates_on(dates: pd.Index, rates: pd.DataFrame) -> pd.DataFrame:
    """Exchange rates for the given days, using the last known rate on market holidays."""
    if rates.empty:
        return pd.DataFrame(index=dates)
    return rates.reindex(rates.index.union(dates)).ffill().reindex(dates)


def convert(
    prices: pd.DataFrame, currencies: dict[str, str], base: str, rates: pd.DataFrame
) -> pd.DataFrame:
    """Prices in the base currency. Days before the first known rate are dropped."""
    on_day = rates_on(prices.index, rates)
    out = prices.copy()
    for ticker in prices.columns:
        if currencies[ticker] != base:
            out[ticker] = prices[ticker] * on_day[pair(currencies[ticker], base)]
    return out.dropna()


def money(amount: float, base: str) -> str:
    """Whole units with the right symbol. Rupees use lakh and crore grouping: ₹12,34,567."""
    symbol = SYMBOLS.get(base, f"{base} ")
    digits = f"{abs(round(amount)):d}"
    sign = "-" if round(amount) < 0 else ""
    if base != "INR":
        return f"{sign}{symbol}{int(digits):,}"
    head, tail = digits[:-3], digits[-3:]
    pairs: list[str] = []
    while head:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return f"{sign}{symbol}{','.join([*pairs, tail])}"
