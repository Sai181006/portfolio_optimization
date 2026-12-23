"""Valuation, currency conversion, exposure and the health check."""

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from portopt import checkup, currency, exposure, portfolio, sample, scenarios
from portopt.checkup import Level, Limits
from portopt.data import PriceData
from portopt.holdings import Lot

DAYS = pd.bdate_range("2023-01-02", periods=700)
START, END = date(2023, 1, 1), date(2025, 12, 1)


def fetcher(**series):
    frame = pd.DataFrame(series, index=DAYS)
    frame.columns = [name.replace("_", ".").replace("FX", "USDINR=X") for name in frame.columns]

    def fetch(tickers, start, end):
        missing = [t for t in tickers if t not in frame]
        if missing:
            raise ValueError(f"no data for {missing}")
        part = frame[list(tickers)]
        return PriceData(part[part.index >= start], "Test", datetime.now(UTC))

    return fetch


def wiggle(seed, scale=0.01):
    return 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0.0003, scale, len(DAYS)))


def test_foreign_shares_are_converted():
    rupee = np.linspace(80, 90, len(DAYS))
    fetch = fetcher(AAPL=np.full(len(DAYS), 200.0), INFY_NS=np.full(len(DAYS), 1500.0), FX=rupee)
    lots = [Lot("AAPL", 1, 100, date(2023, 6, 1)), Lot("INFY.NS", 10, 1000, date(2023, 6, 1))]
    held = portfolio.build(lots, "INR", "INFY.NS", START, END, fetch)
    assert held.values["AAPL"] == pytest.approx(200 * 90)
    assert held.total == pytest.approx(200 * 90 + 15_000)
    # The share price never moved, so all of its return comes from the rupee falling.
    grown = (1 + held.returns["AAPL"]).prod()
    assert grown == pytest.approx(90 / 80)
    # Doubling in dollars is worth more to someone who paid when a dollar cost less.
    then = held.exchange_rate("AAPL", date(2023, 6, 1))
    assert then < 90
    assert held.positions().loc["AAPL", "Gain %"] == pytest.approx(2 * 90 / then - 1)
    assert any("different times" in note for note in held.notes)


def test_missing_rate_for_a_holiday_uses_the_last_one():
    rates = pd.DataFrame(
        {"USDINR=X": [80.0, 82.0]}, index=pd.to_datetime(["2024-01-01", "2024-01-03"])
    )
    prices = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=pd.date_range("2024-01-01", periods=3))
    assert currency.convert(prices, {"A": "USD"}, "INR", rates)["A"].tolist() == [80, 80, 82]


def test_currency_names():
    assert [currency.currency_of(t) for t in ("AAPL", "TCS.NS", "^NSEI", "BRK-B")] == [
        "USD",
        "INR",
        "INR",
        "USD",
    ]
    with pytest.raises(ValueError, match="BRK-B"):
        currency.currency_of("BRK.B")


@pytest.mark.parametrize(
    "amount,base,text",
    [
        (1234567.4, "INR", "₹12,34,567"),
        (123456789, "INR", "₹12,34,56,789"),
        (999, "INR", "₹999"),
        (100000, "INR", "₹1,00,000"),
        (-5000, "INR", "-₹5,000"),
        (-0.2, "INR", "₹0"),
        (1234567, "USD", "$1,234,567"),
    ],
)
def test_money(amount, base, text):
    assert currency.money(amount, base) == text


def test_same_money_in_the_benchmark():
    market = np.linspace(100, 200, len(DAYS))
    fetch = fetcher(A=wiggle(1), M=market)
    held = portfolio.build([Lot("A", 10, 50, DAYS[0].date())], "USD", "M", START, END, fetch)
    value, yearly = held.same_money_in_benchmark()
    assert value == pytest.approx(1000)
    assert yearly > 0
    undated = portfolio.build([Lot("A", 10, 50)], "USD", "M", START, END, fetch)
    assert undated.same_money_in_benchmark() is None
    assert undated.yearly_return() is None


def test_missing_benchmark_is_a_note_not_a_failure():
    held = portfolio.build(
        [Lot("A", 1), Lot("B", 1)], "USD", "NOPE", START, END, fetcher(A=wiggle(1), B=wiggle(2))
    )
    assert held.benchmark is None
    assert any("NOPE" in note for note in held.notes)
    assert held.positions()["Gain"].isna().all()
    checkup.check(held)


def test_risk_shares_add_up_and_match_theory():
    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0, [0.01, 0.02], (20_000, 2)), columns=["calm", "wild"])
    shares = exposure.risk_shares(returns, pd.Series({"calm": 0.5, "wild": 0.5}))
    assert shares.sum() == pytest.approx(1)
    assert shares["wild"] == pytest.approx(0.8, abs=0.02)  # 4 parts variance against 1
    assert exposure.effective_number(pd.Series([0.25] * 4)) == pytest.approx(4)


def test_betas_and_shock():
    rng = np.random.default_rng(1)
    market = pd.Series(rng.normal(0, 0.01, 5000))
    returns = pd.DataFrame({"double": 2 * market, "none": rng.normal(0, 0.01, 5000)})
    betas = exposure.betas(returns, market)
    assert betas["double"] == pytest.approx(2)
    assert betas["none"] == pytest.approx(0, abs=0.05)
    change = scenarios.market_shock(betas, pd.Series({"double": 100.0, "none": 100.0}), -0.6)
    assert change["double"] == -100  # a holding cannot lose more than it is worth


def test_likely_loss_ignores_a_lucky_past():
    rng = np.random.default_rng(2)
    flat = pd.DataFrame(rng.normal(0, 0.01, (1000, 2)), columns=["A", "B"])
    weights = pd.Series({"A": 0.5, "B": 0.5})
    lucky = scenarios.likely_loss(flat + 0.01, weights, 1000)
    assert lucky == pytest.approx(scenarios.likely_loss(flat, weights, 1000))
    assert lucky > 0


def test_demo_shows_the_checks():
    held = portfolio.demo()
    titles = " ".join(finding.title for finding in checkup.check(held))
    for part in ("of your money", "of your risk", "same bet", "lower tax"):
        assert part in titles
    levels = [finding.level for finding in checkup.check(held)]
    assert levels == sorted(levels, reverse=True)


def test_demo_past_prices_do_not_change_from_day_to_day():
    early = sample.demo_prices().loc["2020-01-01":"2020-01-03", "SOFTCO"]
    assert early.tolist() == sample.demo_prices()["SOFTCO"].iloc[: len(early)].tolist()


def test_balanced_portfolio_is_not_nagged():
    fetch = fetcher(**{name: wiggle(i) for i, name in enumerate("ABCDE")}, M=wiggle(9))
    prices = fetch(list("ABCDE"), "2023-01-01", "").prices.iloc[-1]
    lots = [Lot(name, 1000 / prices[name]) for name in "ABCDE"]
    held = portfolio.build(lots, "USD", "M", START, END, fetch)
    assert [f.level for f in checkup.check(held)] == [Level.GOOD]
    strict = checkup.check(held, Limits(largest_holding=0.1))
    assert sum("of your money" in f.title for f in strict) == 5
