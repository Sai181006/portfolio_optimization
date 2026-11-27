import pytest

from portopt import rates

REAL_LATEST_RATE = rates.latest_rate

CSV = "observation_date,DTB3\n2024-01-02,5.24\n2024-01-03,.\n2024-01-04,5.20\n"


def test_parse_skips_gaps_and_converts_percent():
    series = rates.parse_fred_csv(CSV)
    assert len(series) == 2
    assert series.iloc[-1] == pytest.approx(0.052)


def test_download_is_cached(tmp_path, monkeypatch):
    calls = []

    def fake():
        calls.append(1)
        return CSV

    monkeypatch.setattr(rates, "download_rates", fake)
    cache = tmp_path / "rates.csv"
    rates.treasury_bill_rates(cache)
    rates.treasury_bill_rates(cache)
    assert len(calls) == 1


def test_latest_rate_falls_back(monkeypatch):
    def fail():
        raise OSError("offline")

    monkeypatch.setattr(rates, "treasury_bill_rates", fail)
    rate, source = REAL_LATEST_RATE()
    assert rate == rates.FALLBACK_RATE
    assert "assumed" in source
