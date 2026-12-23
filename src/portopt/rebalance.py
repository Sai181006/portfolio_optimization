"""Turn target weights into a list of trades, with fees and tax."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from portopt.currency import money
from portopt.holdings import Lot
from portopt.portfolio import Portfolio

DUST = 0.0005  # target weights below this are treated as zero


@dataclass(frozen=True)
class Costs:
    """Charges on each trade, in hundredths of a percent (basis points)."""

    buy_bps: float = 10.0
    sell_bps: float = 10.0
    per_sale: float = 0.0


@dataclass(frozen=True)
class TaxRules:
    short_term: float = 0.0
    long_term: float = 0.0
    exemption: float = 0.0  # long-term gains free of tax each year
    cess: float = 0.0  # extra charge on the tax itself


# Delivery trades: 0.1% transaction tax each way, 0.015% stamp duty on buying, exchange fees.
INDIA_COSTS = Costs(buy_bps=12.0, sell_bps=11.0)
# Listed shares and equity funds, tax year 2026-27. Other assets have other rules.
INDIA_TAX = TaxRules(short_term=0.20, long_term=0.125, exemption=125_000, cess=0.04)


@dataclass(frozen=True)
class Plan:
    trades: pd.DataFrame  # Action, Shares, Price, Value, Weight now, Weight after
    quantities: pd.Series
    target: pd.Series
    fees: float
    tax: float
    gains: tuple[float, float]  # short term, long term
    cash_left: float
    notes: tuple[str, ...] = ()

    @property
    def cost(self) -> float:
        return self.fees + self.tax


def cap_weights(weights: pd.Series, limit: float) -> pd.Series:
    """Limit the largest weight and hand the excess to the others in proportion."""
    if limit * len(weights) < 1 - 1e-9:
        raise ValueError(f"A {limit:.0%} limit needs at least {int(np.ceil(1 / limit))} holdings.")
    out = weights.astype(float).copy()
    fixed = pd.Series(False, index=out.index)
    while (over := (out > limit + 1e-12) & ~fixed).any():
        fixed |= over
        out[fixed] = limit
        room = 1 - limit * int(fixed.sum())
        free = out[~fixed]
        out[~fixed] = free / free.sum() * room if free.sum() > 0 else room / max(len(free), 1)
    return out


def realised(
    lots: list[Lot],
    quantity: float,
    price: float,
    unit_cost: Callable[[Lot], float | None],
    today: date,
) -> tuple[float, float, float]:
    """Short- and long-term gains from selling the oldest shares first, and unknown sales."""
    short = long = unknown = 0.0
    oldest = sorted(lots, key=lambda lot: lot.bought or date.max)
    for lot in oldest:
        sold = min(lot.quantity, quantity)
        if sold <= 0:
            break
        quantity -= sold
        cost = unit_cost(lot)
        if cost is None:
            unknown += sold * price
            continue
        gain = sold * (price - cost)
        if lot.long_term(today):
            long += gain
        else:
            short += gain
    return short, long, unknown


def tax_due(short: float, long: float, rules: TaxRules) -> float:
    """Tax on this year's gains. Short-term losses reduce long-term gains, not the reverse."""
    if short < 0:
        long, short = long + short, 0.0
    taxable = max(long - rules.exemption, 0.0)
    return (short * rules.short_term + taxable * rules.long_term) * (1 + rules.cess)


def _round_down(shares: pd.Series, whole: bool) -> pd.Series:
    # The small addition stops 9.999999999 shares from becoming 9.
    return np.floor(shares + 1e-9) if whole else shares


def _buy(
    gap: pd.Series, prices: pd.Series, budget: float, fee: float, whole: bool
) -> tuple[pd.Series, float]:
    """Spend at most the budget on the holdings that are furthest below target."""
    want = gap.clip(lower=0)
    spend = budget / (1 + fee)
    if want.sum() <= 0 or spend <= 0:
        return want * 0, budget
    shares = _round_down(want * min(1.0, spend / want.sum()) / prices, whole)
    left = spend - float((shares * prices).sum())
    while whole:
        # One more share only where the holding stays closer to its target than before.
        short_by = want - shares * prices
        options = short_by[(prices <= left) & (short_by > prices / 2)]
        if options.empty:
            break
        pick = options.idxmax()
        shares[pick] += 1
        left -= prices[pick]
    return shares, budget - float((shares * prices).sum()) * (1 + fee)


def plan(
    portfolio: Portfolio,
    target: Mapping[str, float] | pd.Series,
    new_money: float = 0.0,
    sell: bool = True,
    band: float = 0.01,
    costs: Costs | None = None,
    tax: TaxRules | None = None,
    whole_shares: bool = True,
) -> Plan:
    """Trades that move a portfolio toward target weights without spending money it lacks.

    Holdings within the band of their target are left alone. With sell=False only the
    new money is used, which avoids tax.
    """
    costs, tax = costs or Costs(), tax or TaxRules()
    prices, held = portfolio.last_prices, portfolio.quantities
    goal = pd.Series(dict(target), dtype=float).reindex(held.index)
    if goal.isna().any() or (goal < 0).any() or not np.isclose(goal.sum(), 1, atol=1e-4):
        raise ValueError("Target weights must cover every holding and add up to 100%.")
    # Solvers leave dust such as 0.0001%. Selling out completely beats keeping one share.
    goal = goal.where(goal >= DUST, 0.0)
    goal /= goal.sum()
    if new_money < 0 or not np.isfinite(new_money):
        raise ValueError("New money cannot be negative.")
    if not sell and new_money == 0:
        raise ValueError("Enter an amount to invest, or allow selling.")

    total = portfolio.total + new_money
    gap = goal * total - portfolio.values
    if sell:
        gap = gap.where(gap.abs() >= band * total, 0.0)

    sold = pd.Series(0.0, index=held.index)
    if sell:
        sold = _round_down((-gap).clip(lower=0) / prices, whole_shares).clip(upper=held)
        leaving = (goal == 0) & (gap < 0)
        sold[leaving] = held[leaving]
    proceeds = float((sold * prices).sum())
    fees = proceeds * costs.sell_bps / 1e4 + costs.per_sale * int((sold > 0).sum())

    budget = new_money + proceeds - fees
    bought, cash_left = _buy(gap, prices, budget, costs.buy_bps / 1e4, whole_shares)
    spent = float((bought * prices).sum())
    fees += spent * costs.buy_bps / 1e4

    short = long = unknown = 0.0
    for ticker in sold.index[sold > 0]:
        lots = [lot for lot in portfolio.lots if lot.ticker == ticker]
        a, b, c = realised(
            lots,
            float(sold[ticker]),
            float(prices[ticker]),
            portfolio.unit_cost,
            portfolio.today,
        )
        short, long, unknown = short + a, long + b, unknown + c

    after = held + bought - sold
    after_value = after * prices
    moved = bought - sold
    trades = pd.DataFrame(
        {
            "Action": np.where(moved > 0, "Buy", "Sell"),
            "Shares": moved.abs(),
            "Price": prices,
            "Value": moved.abs() * prices,
            "Weight now": portfolio.weights,
            "Weight after": after_value / after_value.sum(),
            "Target": goal,
        }
    )[moved != 0]
    notes = []
    if unknown:
        notes.append(
            f"Tax leaves out sales worth {money(unknown, portfolio.base)}: their cost is missing."
        )
    undated = {lot.ticker for lot in portfolio.lots if lot.bought is None}
    if undated & set(sold.index[sold > 0]) and tax != TaxRules():
        notes.append("Shares with no purchase date are taxed as short term, the higher rate.")
    abroad = [t for t in sold.index[sold > 0] if portfolio.currencies[str(t)] != "INR"]
    if abroad and tax == INDIA_TAX:
        notes.append(f"India taxes foreign shares differently: check {', '.join(abroad)}.")
    return Plan(
        trades=trades.sort_values(["Action", "Value"], ascending=[False, False]),
        quantities=after,
        target=goal,
        fees=fees,
        tax=tax_due(short, long, tax),
        gains=(short, long),
        cash_left=cash_left,
        notes=tuple(notes),
    )
