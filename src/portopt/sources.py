"""Where prices come from: one function per provider, all returning the same shape.

Each provider takes tickers and a date range (end date excluded) and returns adjusted
closes, one column per ticker. It raises SourceDown when the provider fails, and
UnknownTickers when the provider works but does not have a ticker.
"""

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import pandas as pd
import requests
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError, YFTickerMissingError

TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{ticker}/prices"
DEFAULT_ORDER = "tiingo,yahoo"
FAILURES_BEFORE_PAUSE = 3
PAUSE_SECONDS = 300

logger = logging.getLogger(__name__)

Fetch = Callable[[Sequence[str], str, str], pd.DataFrame]


class SourceDown(Exception):
    """The provider could not be reached, refused the request or sent bad data."""


class UnknownTickers(Exception):
    """The provider answered but has no prices for some tickers."""

    def __init__(self, tickers: Sequence[str]) -> None:
        self.tickers = list(tickers)
        super().__init__(f"no data for {', '.join(tickers)}")


def _combine(columns: dict[str, pd.Series], missing: list[str], start: str, end: str):
    if missing:
        raise UnknownTickers(missing)
    frame = pd.DataFrame(columns).sort_index()
    return frame[(frame.index >= pd.Timestamp(start)) & (frame.index < pd.Timestamp(end))]


def fetch_yahoo(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted closes from Yahoo Finance.

    Tickers are requested one at a time because yf.download hides failures: a rate limit
    and a misspelled ticker both come back as an empty column.
    """
    yf.config.debug.hide_exceptions = False
    columns, missing = {}, []
    for ticker in tickers:
        try:
            history = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
        except (YFTickerMissingError, YFPricesMissingError):
            missing.append(ticker)
            continue
        except Exception as error:  # yfinance passes on errors from several libraries
            raise SourceDown(type(error).__name__) from error
        if history.empty:
            missing.append(ticker)
            continue
        close = history["Close"]
        # Exchanges use different time zones; only the trading date matters here.
        close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
        columns[ticker] = close
    return _combine(columns, missing, start, end)


def fetch_tiingo(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted closes from Tiingo. Uses one request per ticker."""
    key = os.environ.get("TIINGO_API_KEY", "")
    columns, missing = {}, []
    for ticker in tickers:
        try:
            response = requests.get(
                TIINGO_URL.format(ticker=ticker),
                params={"startDate": start, "endDate": end},
                headers={"Authorization": f"Token {key}"},
                timeout=15,
            )
            if response.status_code == 404:
                missing.append(ticker)
                continue
            if not response.ok:
                raise SourceDown(f"HTTP {response.status_code}")
            rows = response.json()
            if not rows:
                missing.append(ticker)
                continue
            dates = pd.DatetimeIndex([row["date"][:10] for row in rows])
            columns[ticker] = pd.Series([float(row["adjClose"]) for row in rows], index=dates)
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            raise SourceDown(type(error).__name__) from error
    return _combine(columns, missing, start, end)


def _us_only(tickers: Sequence[str]) -> bool:
    """Exchange suffixes (.NS), indexes (^NSEI) and currencies (USDINR=X) are Yahoo notation."""
    return not any(set(".^=") & set(ticker) for ticker in tickers)


@dataclass
class Source:
    """A provider plus a simple circuit breaker, so a dead one is not asked every time."""

    label: str
    fetch: Fetch
    usable: Callable[[Sequence[str]], bool] = lambda tickers: True
    failures: int = 0
    paused_until: float = 0.0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def get(self, tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
        if time.monotonic() < self.paused_until:
            raise SourceDown("paused after repeated failures")
        try:
            prices = self.fetch(tickers, start, end)
        except SourceDown:
            with self._lock:
                self.failures += 1
                if self.failures >= FAILURES_BEFORE_PAUSE:
                    self.paused_until = time.monotonic() + PAUSE_SECONDS
            raise
        except UnknownTickers:
            self._recovered()
            raise
        self._recovered()
        return prices

    def _recovered(self) -> None:
        with self._lock:
            self.failures, self.paused_until = 0, 0.0


SOURCES = {
    "tiingo": Source(
        "Tiingo",
        fetch_tiingo,
        lambda tickers: bool(os.environ.get("TIINGO_API_KEY")) and _us_only(tickers),
    ),
    "yahoo": Source("Yahoo Finance", fetch_yahoo),
}


def active_sources(tickers: Sequence[str]) -> list[Source]:
    """Providers to try, in order. PORTOPT_SOURCES changes the order or drops some."""
    names = os.environ.get("PORTOPT_SOURCES", DEFAULT_ORDER).lower().split(",")
    names = [name.strip() for name in names if name.strip() and name.strip() != "none"]
    unknown = sorted(set(names) - set(SOURCES))
    if unknown:
        raise ValueError(f"Unknown price source in PORTOPT_SOURCES: {', '.join(unknown)}")
    return [SOURCES[name] for name in names if SOURCES[name].usable(tickers)]
