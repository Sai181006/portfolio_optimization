import numpy as np
import pandas as pd
import pytest

from portopt import data


def test_parse_tickers_keeps_order_and_removes_duplicates():
    assert data.parse_tickers(" msft, aapl ,MSFT,") == ["MSFT", "AAPL"]


def test_parse_tickers_needs_two():
    with pytest.raises(ValueError, match="at least two"):
        data.parse_tickers("AAPL")


def test_columns_follow_requested_order(prices):
    assert list(data.clean_prices(prices, ["MID", "ABC"]).columns) == ["MID", "ABC"]


def test_unknown_ticker_is_reported(prices):
    with pytest.raises(ValueError, match="NOPE"):
        data.clean_prices(prices, ["ABC", "NOPE"])


def test_too_little_common_history_fails(prices):
    prices.loc[prices.index[:-20], "ABC"] = np.nan
    with pytest.raises(ValueError, match="Only 20 days"):
        data.clean_prices(prices, ["ABC", "ZED"])


def test_shortened_history_warns(prices):
    prices.loc[prices.index[:300], "ABC"] = np.nan
    with pytest.warns(UserWarning, match="ABC starts"):
        assert len(data.clean_prices(prices, ["ABC", "ZED"])) == 600


def test_split_applied_to_two_days_only_is_ignored(prices):
    """What Yahoo returns for GOLDBEES.NS in December 2019."""
    raw = prices.copy()
    raw.iloc[300:302, 0] /= 100
    cleaned = data.clean_prices(raw, list(raw.columns))
    assert len(cleaned) == len(prices)
    assert data.calculate_returns(cleaned).abs().max().max() < 0.25
    note = data.repair_notes(raw, list(raw.columns))[0]
    assert raw.columns[0] in note and f"{raw.index[300]:%Y-%m-%d}" in note


def test_real_crash_and_real_split_are_kept(prices):
    raw = prices.copy()
    raw.iloc[300:, 0] /= 5  # never comes back
    raw.iloc[400:402, 1] *= 0.6  # comes back, but could be real
    pd.testing.assert_frame_equal(data.clean_prices(raw, list(raw.columns)), raw)
    assert data.repair_notes(raw, list(raw.columns)) == []


def test_one_late_holding_does_not_hold_back_the_rest(prices):
    raw, name = prices.copy(), prices.columns[0]
    raw.iloc[-2:, 0] = float("nan")
    cleaned = data.clean_prices(raw, list(raw.columns))
    assert cleaned.index[-1] == raw.index[-1]
    assert cleaned[name].iloc[-1] == raw[name].iloc[-3]
    assert name in data.repair_notes(raw, list(raw.columns))[0]


def test_a_holding_that_stopped_trading_is_not_filled_forever(prices):
    raw = prices.copy()
    raw.iloc[-30:, 0] = float("nan")
    assert (
        data.clean_prices(raw, list(raw.columns)).index[-1] == raw.index[-30 + data.FILL_DAYS - 1]
    )


def test_weekend_prices_of_one_asset_add_no_days(prices):
    weekend = prices.index[3] + pd.Timedelta(days=1)
    raw = pd.concat([prices, pd.DataFrame({prices.columns[0]: 100.0}, index=[weekend])])
    assert weekend.day_name() == "Saturday"
    assert weekend not in data.clean_prices(raw, list(prices.columns)).index
