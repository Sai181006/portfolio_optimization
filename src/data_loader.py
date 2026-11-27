import warnings

import pandas as pd
import yfinance as yf

MIN_OBSERVATIONS = 60


def parse_tickers(text):
    """Split comma separated input into unique upper-case tickers, keeping order."""
    tickers = list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
    if len(tickers) < 2:
        raise ValueError("Enter at least two different tickers.")
    return tickers


def clean_prices(prices, tickers):
    """Validate downloaded prices and return them in the requested ticker order."""
    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise ValueError(f"No price data for: {', '.join(missing)}")

    prices = prices[tickers]
    common = prices.dropna()
    if len(common) < MIN_OBSERVATIONS:
        counts = ", ".join(f"{t}: {prices[t].count()}" for t in tickers)
        raise ValueError(
            f"Only {len(common)} days have prices for every ticker "
            f"(need {MIN_OBSERVATIONS}). Days per ticker: {counts}"
        )

    if len(common) < 0.9 * len(prices):
        latest = max(tickers, key=lambda t: prices[t].first_valid_index())
        warnings.warn(
            f"Sample shortened to {len(common)} of {len(prices)} days; "
            f"{latest} starts on {prices[latest].first_valid_index():%Y-%m-%d}.",
            stacklevel=2,
        )
    return common


def get_stock_data(tickers, start_date, end_date):
    """Download adjusted close prices from Yahoo Finance."""
    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise ValueError("No price data returned. Check the tickers, dates and connection.")

    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return clean_prices(close, tickers)


def calculate_returns(price_data):
    """Daily simple returns."""
    return price_data.pct_change(fill_method=None).dropna()
