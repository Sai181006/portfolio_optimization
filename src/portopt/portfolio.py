"""The service every interface uses: turns lots into a valued portfolio.

The web app, the API and the command line all call build(). Prices arrive through the
`fetch` argument, so tests and the demo can supply their own without a network.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from functools import cached_property

import pandas as pd

from portopt import currency, data, holdings, sample
from portopt.data import PriceData
from portopt.holdings import Lot

Fetch = Callable[[Sequence[str], str, str], PriceData]
# Funds, not index levels: their adjusted prices include dividends, as the holdings' do.
BENCHMARKS = {"INR": "NIFTYBEES.NS", "USD": "SPY"}


@dataclass(frozen=True)
class Portfolio:
    """Holdings with prices, all in one currency."""

    lots: tuple[Lot, ...]
    base: str
    prices: pd.DataFrame
    currencies: dict[str, str]
    rates: pd.DataFrame
    benchmark_name: str
    benchmark: pd.Series | None
    source: str
    stale: bool = False
    notes: tuple[str, ...] = ()

    @property
    def today(self) -> date:
        """The day of the latest price. Everything is measured as of this day."""
        return self.prices.index[-1].date()

    @cached_property
    def quantities(self) -> pd.Series:
        return holdings.quantities(self.lots)

    @property
    def last_prices(self) -> pd.Series:
        return self.prices.iloc[-1]

    @property
    def values(self) -> pd.Series:
        return self.quantities * self.last_prices

    @property
    def total(self) -> float:
        return float(self.values.sum())

    @property
    def weights(self) -> pd.Series:
        return self.values / self.total

    @cached_property
    def returns(self) -> pd.DataFrame:
        return data.calculate_returns(self.prices)

    @property
    def benchmark_returns(self) -> pd.Series | None:
        if self.benchmark is None:
            return None
        on_days = self.benchmark.reindex(self.prices.index).ffill().dropna()
        return on_days.pct_change(fill_method=None).dropna()

    @property
    def history(self) -> pd.Series:
        """Value of today's holdings on past days. Not a record of past trading."""
        return self.prices @ self.quantities

    def exchange_rate(self, ticker: str, day: date | None = None) -> float:
        name = self.currencies[ticker]
        if name == self.base:
            return 1.0
        series = self.rates[currency.pair(name, self.base)].dropna()
        known = series if day is None else series[: pd.Timestamp(day)]
        return float(known.iloc[-1]) if len(known) else float("nan")

    def unit_cost(self, lot: Lot) -> float | None:
        """Cost per share in the base currency, at the exchange rate of the purchase day.

        Without a purchase date (or a rate that far back) today's rate is used, which
        leaves currency gains out.
        """
        if lot.cost is None:
            return None
        rate = self.exchange_rate(lot.ticker, lot.bought)
        return lot.cost * (rate if rate == rate else self.exchange_rate(lot.ticker))

    def positions(self) -> pd.DataFrame:
        """One row per ticker."""
        rows = {}
        for ticker, quantity in self.quantities.items():
            name = str(ticker)
            lots = [lot for lot in self.lots if lot.ticker == name]
            costs = [self.unit_cost(lot) for lot in lots]
            cost = None
            if all(each is not None for each in costs):
                cost = sum(lot.quantity * (c or 0) for lot, c in zip(lots, costs, strict=True))
            value = float(self.values[name])
            rows[name] = {
                "Quantity": quantity,
                "Price": float(self.last_prices[name]),
                "Value": value,
                "Weight": value / self.total,
                "Cost": cost,
                "Gain": value - cost if cost is not None else None,
                "Gain %": value / cost - 1 if cost else None,
                "Day change": float(self.returns[name].iloc[-1]),
            }
        return pd.DataFrame.from_dict(rows, orient="index").astype(float)

    def purchases(self) -> list[tuple[date, float]] | None:
        """Dated cost of every lot in the base currency, or None if any is unknown."""
        flows = []
        for lot in self.lots:
            if lot.cost is None or lot.bought is None:
                return None
            rate = self.exchange_rate(lot.ticker, lot.bought)
            if rate != rate:  # no exchange rate that far back
                return None
            flows.append((lot.bought, lot.quantity * lot.cost * rate))
        return flows

    def yearly_return(self) -> float | None:
        """Money-weighted return (XIRR). Leaves out dividends paid and shares already sold."""
        flows = self.purchases()
        if flows is None:
            return None
        paid = [(day, -amount) for day, amount in flows]
        return holdings.money_weighted_return([*paid, (self.today, self.total)])

    def same_money_in_benchmark(self) -> tuple[float, float | None] | None:
        """Value and yearly return had each purchase gone into the benchmark instead."""
        flows = self.purchases()
        if flows is None or self.benchmark is None:
            return None
        units = 0.0
        for day, amount in flows:
            after = self.benchmark[pd.Timestamp(day) :]
            if self.benchmark.index[0].date() > day or after.empty:
                return None
            units += amount / float(after.iloc[0])
        value = units * float(self.benchmark.iloc[-1])
        paid = [(day, -amount) for day, amount in flows]
        return value, holdings.money_weighted_return([*paid, (self.today, value)])


def build(
    lots: Sequence[Lot],
    base: str = "INR",
    benchmark: str | None = None,
    start: date = date(2018, 1, 1),
    end: date | None = None,
    fetch: Fetch | None = None,
    currency_of: Callable[[str], str] = currency.currency_of,
) -> Portfolio:
    """Fetch prices, convert them to the base currency and value the holdings."""
    fetch = fetch or data.fetch_prices
    benchmark = benchmark or BENCHMARKS[base]
    until = (end or date.today()).isoformat()
    tickers = list(holdings.quantities(lots).index)
    currencies = {name: currency_of(name) for name in tickers}
    first_purchase = min((lot.bought for lot in lots if lot.bought), default=start)
    earliest = min(start, first_purchase).isoformat()

    found = fetch(tickers, start.isoformat(), until)
    notes = list(found.notes)
    stale = found.stale

    benchmark_currency = currency_of(benchmark)
    rates = pd.DataFrame()
    needed = currency.pairs_needed([*currencies.values(), benchmark_currency], base)
    if needed:
        exchange = fetch(needed, earliest, until)
        rates, stale = exchange.prices, stale or exchange.stale
        notes += exchange.notes

    prices = currency.convert(found.prices, currencies, base, rates)
    if len(prices) < data.MIN_OBSERVATIONS:
        raise ValueError("Too little price history once exchange rates are applied.")

    market = None
    try:
        frame = fetch([benchmark], earliest, until)
        market = currency.convert(frame.prices, {benchmark: benchmark_currency}, base, rates)[
            benchmark
        ]
        market = market[: prices.index[-1]]
    except ValueError as error:
        notes.append(f"No comparison with {benchmark}: {error}")

    if len(set(currencies.values())) > 1:
        notes.append(
            "Your holdings trade in markets that close at different times, so the links "
            "between them look slightly weaker than they are."
        )
    return Portfolio(
        lots=tuple(lots),
        base=base,
        prices=prices,
        currencies=currencies,
        rates=rates,
        benchmark_name=benchmark,
        benchmark=market,
        source=found.summary,
        stale=stale,
        notes=tuple(dict.fromkeys(notes)),
    )


def demo() -> Portfolio:
    """Made-up holdings and prices, so the app has something to show without a network."""
    return build(
        sample.demo_lots(),
        base="INR",
        benchmark=sample.DEMO_MARKET,
        start=date(2020, 1, 1),
        fetch=sample.demo_fetch,
        currency_of=lambda ticker: "INR",
    )
