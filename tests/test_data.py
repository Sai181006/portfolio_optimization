import numpy as np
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


def test_cache_avoids_second_download(prices, tmp_path, monkeypatch):
    calls = []

    def fake_download(*args):
        calls.append(args)
        return prices

    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data, "download_prices", fake_download)
    for _ in range(2):
        data.get_prices(["ABC", "ZED"], "2019-01-01", "2020-01-01")
    assert len(calls) == 1
