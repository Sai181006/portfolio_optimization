"""What happens to prices when providers fail."""

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from portopt import data, sources
from portopt.sources import Source, SourceDown, UnknownTickers

NAMES = ["ABC", "ZED"]
START, END = "2019-01-01", "2021-01-01"


class Fake:
    """A provider that returns prices, or raises what it is told to."""

    def __init__(self, result):
        self.result = result
        self.calls = 0

    def __call__(self, tickers, start, end):
        self.calls += 1
        if isinstance(self.result, Exception):
            raise self.result
        frame = self.result[list(tickers)]
        return frame[(frame.index >= start) & (frame.index < end)]


@pytest.fixture
def market():
    index = pd.bdate_range("2019-01-01", date.today() + timedelta(days=5))
    steps = np.random.default_rng(3).normal(0.0004, 0.01, (len(index), 2))
    return pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), index=index, columns=NAMES)


@pytest.fixture
def providers(monkeypatch, tmp_path, market):
    """Two working fake providers and an empty cache."""
    first, second = Fake(market), Fake(market)
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        sources, "SOURCES", {"tiingo": Source("First", first), "yahoo": Source("Second", second)}
    )
    monkeypatch.delenv("PORTOPT_SOURCES", raising=False)
    return first, second


def age_cache(folder, **change):
    for path in folder.glob("*.json"):
        about = json.loads(path.read_text())
        path.write_text(json.dumps({**about, **change}))


def test_first_provider_is_used_and_labelled(providers):
    found = data.fetch_prices(NAMES, START, END)
    assert (found.source, found.stale, providers[1].calls) == ("First", False, 0)


def test_cache_avoids_second_download(providers):
    for _ in range(2):
        found = data.fetch_prices(NAMES, START, END)
    assert providers[0].calls == 1
    assert found.source == "First"


def test_second_provider_covers_for_the_first(providers):
    providers[0].result = SourceDown("HTTP 429")
    found = data.fetch_prices(NAMES, START, END)
    assert (found.source, found.stale) == ("Second", False)
    assert "HTTP 429" in found.notes[0]


def test_one_provider_supplies_every_ticker(providers, market):
    providers[0].result = UnknownTickers(["ZED"])
    found = data.fetch_prices(NAMES, START, END)
    assert found.source == "Second"
    assert providers[1].calls == 1


def test_yesterdays_download_is_found_when_everything_is_down(providers, tmp_path):
    today = date.today()
    data.fetch_prices(NAMES, START, (today - timedelta(days=1)).isoformat())
    providers[0].result = providers[1].result = SourceDown("no connection")
    found = data.fetch_prices(NAMES, START, today.isoformat())
    assert found.stale
    assert found.last_date < today
    assert "Live prices are unavailable" in found.notes[0]
    assert f"{found.last_date:%d %b %Y}" in found.notes[0]


def test_saved_prices_cover_fewer_tickers_and_a_later_start(providers):
    data.fetch_prices(NAMES, START, "2024-01-01")
    providers[0].result = providers[1].result = SourceDown("down")
    with pytest.raises(ValueError, match="No price data"):
        data.fetch_prices([*NAMES, "NEW"], START, "2024-01-01")
    found = data.fetch_prices(["ZED", "ABC"], "2020-06-01", "2023-01-01")
    assert found.prices.index[0] >= pd.Timestamp("2020-06-01")
    assert found.prices.index[-1] < pd.Timestamp("2023-01-01")
    assert not found.stale  # a finished range is complete, however old the file is


def test_misspelled_ticker_is_an_error_not_an_outage(providers):
    data.fetch_prices(NAMES, START, END)
    providers[0].result = providers[1].result = UnknownTickers(["ABCC"])
    with pytest.raises(ValueError, match="ABCC"):
        data.fetch_prices(["ABCC", "ZED"], START, END)


def test_nothing_saved_gives_a_clear_error(providers):
    providers[0].result = providers[1].result = SourceDown("no connection")
    with pytest.raises(ValueError, match="First: no connection; Second: no connection"):
        data.fetch_prices(NAMES, START, END)


def test_every_provider_switched_off_uses_the_cache(providers, monkeypatch):
    data.fetch_prices(NAMES, START, date.today().isoformat())
    age_cache(data.CACHE_DIR, fetched_at=(datetime.now(UTC) - timedelta(days=2)).isoformat())
    monkeypatch.setenv("PORTOPT_SOURCES", "none")
    assert data.fetch_prices(NAMES, START, date.today().isoformat()).stale


def test_range_downloaded_before_it_ended_is_refreshed(providers):
    data.fetch_prices(NAMES, START, END)
    age_cache(data.CACHE_DIR, fetched_at="2020-12-31T12:00:00+00:00")
    data.fetch_prices(NAMES, START, END)
    assert providers[0].calls == 2


def test_damaged_cache_is_ignored(providers, tmp_path):
    data.fetch_prices(NAMES, START, END)
    for path in tmp_path.glob("*.parquet"):
        path.write_bytes(b"broken")
    assert data.fetch_prices(NAMES, START, END).source == "First"
    assert providers[0].calls == 2


def test_get_prices_warns_about_problems(providers):
    providers[0].result = SourceDown("HTTP 500")
    with pytest.warns(UserWarning, match="HTTP 500"):
        assert list(data.get_prices(NAMES, START, END).columns) == NAMES


def test_quality_notes_report_jumps_and_gaps(market):
    prices = market.iloc[:300].copy()
    prices.iloc[200:, 0] *= 2
    prices = prices.drop(prices.index[50:62])
    notes = " ".join(data.quality_notes(prices))
    assert "ABC moved more than 25%" in notes
    assert "ZED" not in notes
    assert "No prices for" in notes


def test_repeated_failures_pause_a_provider(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(sources.time, "monotonic", lambda: clock[0])
    fake = Fake(SourceDown("HTTP 429"))
    source = Source("Test", fake)
    for _ in range(sources.FAILURES_BEFORE_PAUSE + 4):
        with pytest.raises(SourceDown):
            source.get(NAMES, START, END)
    assert fake.calls == sources.FAILURES_BEFORE_PAUSE

    clock[0] = sources.PAUSE_SECONDS + 1
    with pytest.raises(SourceDown, match="429"):
        source.get(NAMES, START, END)
    with pytest.raises(SourceDown, match="paused"):
        source.get(NAMES, START, END)
    assert fake.calls == sources.FAILURES_BEFORE_PAUSE + 1


def test_misspelled_tickers_never_pause_a_provider():
    source = Source("Test", Fake(UnknownTickers(["NOPE"])))
    for _ in range(sources.FAILURES_BEFORE_PAUSE + 2):
        with pytest.raises(UnknownTickers):
            source.get(NAMES, START, END)


def test_compare_sources(providers, market):
    providers[1].result = market.copy()
    providers[1].result.loc["2020-03-02", "ABC"] *= 1.05
    table = data.compare_sources(NAMES, START, END)
    assert table.loc["ZED", "agree"] == 1
    days = table.loc["ABC", "days"]
    assert table.loc["ABC", "agree"] == pytest.approx(1 - 2 / days)
    assert table.loc["ABC", "worst_day"] in {"2020-03-02", "2020-03-03"}


def test_comparing_needs_two_sources(providers, monkeypatch):
    monkeypatch.setenv("PORTOPT_SOURCES", "yahoo")
    with pytest.raises(ValueError, match="TIINGO_API_KEY"):
        data.compare_sources(NAMES, START, END)
