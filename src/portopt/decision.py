"""Is a change worth making? It has to beat doing nothing, on the user's own holdings."""

from dataclasses import dataclass

import pandas as pd

from portopt import exposure, jobs, report
from portopt.portfolio import Portfolio
from portopt.rebalance import Plan, cap_weights
from portopt.strategies import STRATEGIES, Strategy

KEEP = "Keep my mix"
ONE_YEAR = 252
WORTHWHILE_DROP = 0.10  # relative fall in volatility that counts as a real change
SMALL_COST = 0.01  # one-off cost, as a share of the portfolio


@dataclass(frozen=True)
class Decision:
    headline: str
    reasons: tuple[str, ...]
    supported: bool
    risk_now: float
    risk_after: float
    cost_share: float
    study: report.Study | None = None


def fixed(weights: pd.Series) -> Strategy:
    return lambda history, rate: weights


def target_weights(portfolio: Portfolio, name: str, rate: float, limit: float = 1.0) -> pd.Series:
    """A strategy's weights today, from the same amount of history the test uses."""
    recent = portfolio.returns.iloc[-_window(portfolio) :]
    return cap_weights(STRATEGIES[name](recent, rate), limit)


def _window(portfolio: Portfolio) -> int:
    return 504 if len(portfolio.returns) >= 504 + 2 * ONE_YEAR else ONE_YEAR


def compare(
    portfolio: Portfolio,
    rate: float,
    limit: float = 1.0,
    cost_bps: float = 12.0,
    samples: int = 1000,
) -> report.Study:
    """Walk-forward test of every target against today's weights, rebalanced monthly.

    All targets are tested together so the p-values can be corrected for the number of
    attempts. Testing one at a time would let a user try them all and keep the luckiest.
    """
    window, days = _window(portfolio), len(portfolio.returns)
    if days < window + ONE_YEAR:
        raise ValueError(f"A fair test needs {window + ONE_YEAR} days of history; you have {days}.")

    def capped(strategy: Strategy) -> Strategy:
        return lambda history, rate: cap_weights(strategy(history, rate), limit)

    return report.run_study(
        portfolio.returns,
        pd.Series(rate, index=portfolio.returns.index),
        {KEEP: fixed(portfolio.weights)}
        | {name: capped(strategy) for name, strategy in STRATEGIES.items()},
        samples=samples,
        baseline=KEEP,
        window=window,
        cost_bps=cost_bps,
    )


def work(portfolio: Portfolio, rate: float, limit: float, cost_bps: float) -> jobs.Work:
    """The same test as compare(), ready to run in a worker.

    The key leaves out amounts, so people who hold the same mix share one result.
    """
    key = jobs.fingerprint(
        "compare", portfolio.returns, portfolio.weights, float(rate), float(limit), float(cost_bps)
    )
    return jobs.Work(key, compare, (portfolio, rate, limit, cost_bps))


def judge(portfolio: Portfolio, trades: Plan, study: report.Study | None, name: str) -> Decision:
    """Weigh the evidence, the change in risk and the one-off cost."""
    after = trades.quantities * portfolio.last_prices
    now = exposure.volatility(portfolio.returns, portfolio.weights)
    then = exposure.volatility(portfolio.returns, after / after.sum())
    cost = trades.cost / portfolio.total
    drop = 1 - then / now
    direction = "falls" if then < now else "rises"
    reasons = [
        f"Expected yearly volatility {direction} from {now:.1%} to {then:.1%}.",
        f"Fees and tax come to {cost:.2%} of the portfolio, paid once.",
    ]

    result, tested_drop = "Not tested", drop
    if study is not None:
        reached = after / after.sum()
        if (reached - trades.target).abs().max() > 0.05:
            reasons.append(
                "These trades only go part of the way. The test below is of the full target."
            )
        row = study.verdict.loc[name]
        result = row["Verdict"]
        swings = study.metrics["Volatility"]
        tested_drop = 1 - swings[name] / swings[KEEP]
        reasons.append(
            f"In the month-by-month test, this target swung {abs(tested_drop):.0%} "
            f"{'less' if tested_drop > 0 else 'more'} than your mix."
        )
        reasons.append(
            f"In past data the change in Sharpe ratio was {row['Sharpe difference']:+.2f}, but "
            f"anything from {row['Low 95%']:+.2f} to {row['High 95%']:+.2f} fits the evidence."
        )
        reasons.append(
            "The test favours keeping your mix, because you chose it already knowing how these "
            "holdings did."
        )

    # The first figure uses prices the target was built from, so it alone proves little. The
    # tested one uses only later prices, but is about the full target. Both must agree.
    calmer = min(drop, tested_drop) >= WORTHWHILE_DROP
    if trades.trades.empty:
        headline, supported = "No trades needed: you are already close to this target.", False
    elif result == "Better":
        headline, supported = "The evidence supports this change.", True
    elif result == "Worse":
        headline, supported = "Past data argues against this change.", False
    elif calmer and cost <= SMALL_COST:
        headline, supported = "Worth it for lower risk, not for higher returns.", True
    elif calmer:
        headline, supported = (
            "It lowers risk, but the cost is high. New money avoids the tax.",
            False,
        )
    else:
        headline, supported = "Not worth it: no proven gain and little change in risk.", False
    return Decision(headline, tuple(reasons), supported, now, then, cost, study)
