"""Risk-free rate from the 3-month US Treasury bill (FRED series DTB3)."""

import io
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from portopt.data import CACHE_DIR

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
FALLBACK_RATE = 0.04
# India has no simple public download, so this is the last auction result, updated by hand.
INDIA_RATE = (0.0613, "91-day Indian Treasury bill, auction of 16 December 2026")

logger = logging.getLogger(__name__)


def parse_fred_csv(text: str) -> pd.Series:
    """Turn the FRED CSV (percent values) into a daily series of annual rates."""
    frame = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=".")
    series = frame.iloc[:, 0].dropna() / 100
    if series.empty:
        raise ValueError("The rate file contains no data.")
    return series.rename("risk_free")


def download_rates() -> str:
    response = requests.get(URL, timeout=20)
    response.raise_for_status()
    return response.text


def treasury_bill_rates(cache: Path | None = None) -> pd.Series:
    """Daily T-bill rates, refreshed at most once a day."""
    cache = cache or CACHE_DIR / "dtb3.csv"
    if cache.exists() and time.time() - cache.stat().st_mtime < 86_400:
        return parse_fred_csv(cache.read_text())
    try:
        text = download_rates()
        series = parse_fred_csv(text)
    except (OSError, ValueError):
        if cache.exists():
            logger.warning("Rate download failed; using the cached copy.")
            return parse_fred_csv(cache.read_text())
        raise
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text)
    return series


def latest_rate() -> tuple[float, str]:
    """Most recent annual rate and a short description of where it came from."""
    try:
        series = treasury_bill_rates()
    except (OSError, ValueError):
        logger.warning("Rate download failed; assuming %.1f%%.", FALLBACK_RATE * 100)
        return FALLBACK_RATE, "assumed rate (download failed)"
    return float(series.iloc[-1]), f"3-month T-bill on {series.index[-1]:%Y-%m-%d}"


def default_rate(base: str) -> tuple[float, str]:
    """Return on cash in the given currency, and where the figure came from."""
    return INDIA_RATE if base == "INR" else latest_rate()
