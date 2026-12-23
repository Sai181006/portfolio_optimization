"""Trades must never spend money that is not there, and tax must follow the rules."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from portopt import decision, portfolio, rebalance
from portopt.holdings import Lot
from portopt.rebalance import INDIA_COSTS, INDIA_TAX, Costs, TaxRules


@pytest.fixture(scope="module")
def held():
    return portfolio.demo()


def even(held):
    return pd.Series(1 / len(held.weights), index=held.weights.index)


@pytest.mark.parametrize("seed", range(40))
def test_money_always_adds_up(held, seed):
    rng = np.random.default_rng(seed)
    target = pd.Series(rng.dirichlet(np.ones(7) * rng.choice([0.2, 1, 5])), held.weights.index)
    new_money = float(rng.choice([0, 3_000, 75_000]))
    sell = bool(rng.integers(2)) or new_money == 0
    costs = Costs(rng.uniform(0, 80), rng.uniform(0, 80), rng.choice([0, 20]))
    plan = rebalance.plan(held, target, new_money, sell, costs=costs, whole_shares=seed % 3 > 0)
    after = float((plan.quantities * held.last_prices).sum())
    assert (plan.quantities >= 0).all()
    assert plan.cash_left >= -1e-6
    assert after + plan.cash_left + plan.fees == pytest.approx(held.total + new_money)
    if not sell:
        assert (plan.quantities >= held.quantities - 1e-9).all()
        assert plan.tax == 0


def test_reaches_the_target(held):
    plan = rebalance.plan(held, even(held), band=0)
    after = plan.quantities * held.last_prices
    assert (after / after.sum() - 1 / 7).abs().max() < 0.002
    assert plan.quantities.apply(float.is_integer).all()


def test_small_differences_are_left_alone(held):
    assert rebalance.plan(held, held.weights).trades.empty


def test_dust_does_not_leave_one_share_behind(held):
    target = even(held)
    target["LENDCO"] = 1e-7
    assert rebalance.plan(held, target / target.sum()).quantities["LENDCO"] == 0


def test_new_money_goes_to_what_is_furthest_behind(held):
    plan = rebalance.plan(held, even(held), new_money=20_000, sell=False)
    assert set(plan.trades["Action"]) == {"Buy"}
    assert "SOFTCO" not in plan.trades.index


def test_bad_targets(held):
    with pytest.raises(ValueError, match="add up"):
        rebalance.plan(held, even(held) * 0.9)
    with pytest.raises(ValueError, match="amount to invest"):
        rebalance.plan(held, even(held), sell=False)


def test_oldest_shares_are_sold_first():
    lots = [
        Lot("A", 10, 100, date(2026, 6, 1)),
        Lot("A", 10, 50, date(2024, 1, 1)),
        Lot("A", 5, None, date(2026, 7, 1)),
    ]
    today = date(2026, 12, 23)

    def price_paid(lot):
        return lot.cost

    assert rebalance.realised(lots, 10, 200, price_paid, today) == (0, 1500, 0)
    assert rebalance.realised(lots, 15, 200, price_paid, today) == (500, 1500, 0)
    assert rebalance.realised(lots, 25, 200, price_paid, today) == (1000, 1500, 1000)


@pytest.mark.parametrize(
    "short,long,due",
    [
        (100_000, 0, 20_000),
        (0, 125_000, 0),
        (0, 225_000, 12_500),
        (-50_000, 225_000, 6_250),  # a short-term loss reduces long-term gains
        (100_000, -50_000, 20_000),  # a long-term loss cannot reduce short-term gains
        (-10_000, -10_000, 0),
    ],
)
def test_indian_tax(short, long, due):
    assert rebalance.tax_due(short, long, replace(INDIA_TAX, cess=0)) == pytest.approx(due)
    assert rebalance.tax_due(short, long, INDIA_TAX) == pytest.approx(due * 1.04)
    assert rebalance.tax_due(short, long, TaxRules()) == 0


def test_cap_weights():
    capped = rebalance.cap_weights(pd.Series([0.7, 0.2, 0.1]), 0.4)
    assert capped.tolist() == pytest.approx([0.4, 0.4, 0.2])
    assert rebalance.cap_weights(pd.Series([1.0, 0.0, 0.0]), 0.5).sum() == pytest.approx(1)
    with pytest.raises(ValueError, match="at least 5"):
        rebalance.cap_weights(pd.Series([0.5, 0.5]), 0.2)


def test_every_target_is_tested_against_doing_nothing(held):
    study = decision.compare(held, 0.06, limit=0.35, samples=200)
    assert study.verdict.loc[decision.KEEP, "Verdict"] == "Baseline"
    others = study.verdict.drop(index=decision.KEEP)
    assert len(others) == 7
    assert (others["Adjusted p"] >= others["p"]).all()

    target = decision.target_weights(held, "Risk parity", 0.06, 0.35)
    assert target.max() <= 0.35 + 1e-9
    trades = rebalance.plan(held, target, costs=INDIA_COSTS, tax=INDIA_TAX)
    calm = decision.judge(held, trades, study, "Risk parity")
    assert calm.risk_after < calm.risk_now

    def outcome(label):
        table = study.verdict.copy()
        table.loc["Risk parity", "Verdict"] = label
        return decision.judge(held, trades, replace(study, verdict=table), "Risk parity")

    assert outcome("Better").supported
    assert not outcome("Worse").supported
    free = decision.judge(held, replace(trades, tax=0.0), study, "Risk parity")
    assert free.supported and "lower risk" in free.headline
    swings = study.metrics.copy()
    swings.loc["Risk parity", "Volatility"] = swings.loc[decision.KEEP, "Volatility"] * 0.95
    untested = decision.judge(
        held, replace(trades, tax=0.0), replace(study, metrics=swings), "Risk parity"
    )
    assert not untested.supported  # the estimate alone is not enough
    nothing = rebalance.plan(held, held.weights)
    assert "No trades" in decision.judge(held, nothing, None, "x").headline


def test_new_money_that_falls_short_is_admitted(held):
    study = decision.compare(held, 0.06, samples=100)
    part = rebalance.plan(held, even(held), new_money=5_000, sell=False)
    verdict = decision.judge(held, part, study, "Equal weight")
    assert any("part of the way" in reason for reason in verdict.reasons)


def test_short_history_is_refused(held):
    short = replace(held, prices=held.prices.iloc[-300:])
    with pytest.raises(ValueError, match="days of history"):
        decision.compare(short, 0.06)
