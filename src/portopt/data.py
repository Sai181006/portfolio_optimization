"""Price loading, validation and caching."""

import hashlib
import logging
import os
import time
import warnings
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

MIN_OBSERVATIONS = 60
CACHE_DIR = Path(os.environ.get("PORTOPT_CACHE", ".cache"))

logger = logging.getLogger(__name__)


def parse_tickers(text: str) -> list[str]:
    """Split comma separated input into unique upper-case tickers, keeping order."""
    tickers = list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
    if len(tickers) < 2:
        raise ValueError("Enter at least two different tickers.")
    return tickers


def clean_prices(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Validate prices and return the common history in the requested ticker order."""
    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise ValueError(f"No price data for: {', '.join(missing)}")

    prices = prices[list(tickers)].sort_index()
    common = prices.dropna()
    if len(common) < MIN_OBSERVATIONS:
        counts = ", ".join(f"{t}: {prices[t].count()}" for t in tickers)
        raise ValueError(
            f"Only {len(common)} days have prices for every ticker "
            f"(need {MIN_OBSERVATIONS}). Days per ticker: {counts}"
        )
    if (common <= 0).any().any():
        raise ValueError("Prices must be positive.")

    if len(common) < 0.9 * len(prices):
        starts = {t: prices[t].first_valid_index() for t in tickers}
        latest = max(starts, key=lambda t: starts[t])
        warnings.warn(
            f"Sample shortened to {len(common)} of {len(prices)} days; "
            f"{latest} starts on {starts[latest]:%Y-%m-%d}.",
            stacklevel=2,
        )
    return common


def download_prices(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance."""
    # Parallel downloads can lock yfinance's local database, so fetch one at a time.
    data = yf.download(
        list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=False
    )
    if data is None or data.empty:
        raise ValueError("No price data returned. Check the tickers, dates and connection.")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close


def _cache_path(tickers: Sequence[str], start: str, end: str) -> Path:
    key = "|".join([*sorted(tickers), start, end])
    return CACHE_DIR / f"prices_{hashlib.sha256(key.encode()).hexdigest()[:16]}.parquet"


def get_prices(
    tickers: Sequence[str], start: str, end: str, use_cache: bool = True
) -> pd.DataFrame:
    """Validated prices, served from the local cache when possible."""
    path = _cache_path(tickers, start, end)
    # Ranges that reach today can still change, so they expire after a day.
    fresh = path.exists() and (
        end < date.today().isoformat() or time.time() - path.stat().st_mtime < 86_400
    )
    if use_cache and fresh:
        logger.info("Using cached prices from %s", path)
        return clean_prices(pd.read_parquet(path), tickers)

    raw = download_prices(tickers, start, end)
    prices = clean_prices(raw, tickers)
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path)
    return prices


def load_csv(path: str | Path, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Load prices from a CSV file with a date column followed by one column per ticker."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.columns = pd.Index([str(c).strip().upper() for c in prices.columns])
    return clean_prices(prices, list(tickers or prices.columns))


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change(fill_method=None).dropna()
