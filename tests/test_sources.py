"""How each provider's replies and failures are read. No network is used."""

import pandas as pd
import pytest
import requests
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError, YFTzMissingError

from portopt import sources
from portopt.sources import SourceDown, UnknownTickers


def fake_yahoo(monkeypatch, replies):
    class Ticker:
        def __init__(self, name):
            self.reply = replies[name]

        def history(self, **options):
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply

    monkeypatch.setattr(sources.yf, "Ticker", Ticker)


def history(zone, values=(1.0, 2.0, 3.0)):
    index = pd.date_range("2024-01-02", periods=len(values), tz=zone)
    return pd.DataFrame({"Close": values}, index=index)


def test_yahoo_lines_up_exchanges_in_different_time_zones(monkeypatch):
    fake_yahoo(monkeypatch, {"A": history("America/New_York"), "B.NS": history("Asia/Kolkata")})
    frame = sources.fetch_yahoo(["A", "B.NS"], "2024-01-01", "2024-01-04")
    assert list(frame.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert frame.notna().all().all()


def test_yahoo_rate_limit_is_an_outage_even_for_one_ticker(monkeypatch):
    fake_yahoo(monkeypatch, {"A": history("UTC"), "B": YFRateLimitError()})
    with pytest.raises(SourceDown, match="RateLimit"):
        sources.fetch_yahoo(["A", "B"], "2024-01-01", "2024-02-01")


def test_yahoo_unknown_tickers_are_all_named(monkeypatch):
    fake_yahoo(
        monkeypatch,
        {"A": history("UTC"), "B": YFTzMissingError("B"), "C": YFPricesMissingError("C", "")},
    )
    with pytest.raises(UnknownTickers) as caught:
        sources.fetch_yahoo(["A", "B", "C"], "2024-01-01", "2024-02-01")
    assert caught.value.tickers == ["B", "C"]


class Reply:
    def __init__(self, status, rows=None):
        self.status_code, self.rows, self.ok = status, rows, status < 400

    def json(self):
        return self.rows


ROWS = [
    {"date": "2024-01-02T00:00:00.000Z", "close": 10, "adjClose": 9.5},
    {"date": "2024-01-03T00:00:00.000Z", "close": 11, "adjClose": 10.5},
]


def test_tiingo_reads_adjusted_closes_and_drops_the_end_date(monkeypatch):
    seen = {}

    def get(url, **options):
        seen.update(options, url=url)
        return Reply(200, ROWS)

    monkeypatch.setenv("TIINGO_API_KEY", "secret")
    monkeypatch.setattr(sources.requests, "get", get)
    frame = sources.fetch_tiingo(["SPY"], "2024-01-01", "2024-01-03")
    assert frame["SPY"].tolist() == [9.5]
    assert "secret" not in seen["url"] + str(seen["params"])


@pytest.mark.parametrize(
    "reply,error",
    [
        (Reply(429), SourceDown),
        (Reply(401), SourceDown),
        (Reply(200, {"detail": "limit"}), SourceDown),
        (Reply(404), UnknownTickers),
        (Reply(200, []), UnknownTickers),
    ],
)
def test_tiingo_failures(monkeypatch, reply, error):
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: reply)
    with pytest.raises(error):
        sources.fetch_tiingo(["SPY"], "2024-01-01", "2024-02-01")


def test_tiingo_connection_error(monkeypatch):
    def get(*args, **options):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(sources.requests, "get", get)
    with pytest.raises(SourceDown, match="ConnectionError"):
        sources.fetch_tiingo(["SPY"], "2024-01-01", "2024-02-01")


def labels(tickers):
    return [source.label for source in sources.active_sources(tickers)]


def test_source_order(monkeypatch):
    monkeypatch.delenv("PORTOPT_SOURCES", raising=False)
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    assert labels(["SPY"]) == ["Yahoo Finance"]
    monkeypatch.setenv("TIINGO_API_KEY", "key")
    assert labels(["SPY"]) == ["Tiingo", "Yahoo Finance"]
    assert labels(["SPY", "INFY.NS"]) == ["Yahoo Finance"]
    monkeypatch.setenv("PORTOPT_SOURCES", "none")
    assert labels(["SPY"]) == []
    monkeypatch.setenv("PORTOPT_SOURCES", "bloomberg")
    with pytest.raises(ValueError, match="bloomberg"):
        labels(["SPY"])
