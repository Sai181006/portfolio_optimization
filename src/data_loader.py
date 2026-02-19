import yfinance as yf
import pandas as pd
def get_stock_data(tickers, start_date, end_date):
    data = yf.download(tickers, start=start_date, end=end_date)

    # Always extract Close price
    close_prices = data["Close"]

    return close_prices
    
    return adj_close
def calculate_returns(price_data):
    """
    Calculates daily log returns.
    
    Returns:
    pd.DataFrame: Daily returns
    """
    returns = price_data.pct_change().dropna()
    return returns