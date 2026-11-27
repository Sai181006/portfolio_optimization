"""Decide whether a strategy really beats the equal weight baseline.

A higher backtest Sharpe ratio is not enough. A strategy is called better only when
the difference survives resampling, a correction for testing several strategies at
once, and higher trading costs.
"""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from portopt import metrics
from portopt.backtest import Result
from portopt.strategies import BASELINE

TRADING_DAYS = 252
EULER = 0.5772156649


def block_indices(length: int, block: int, samples: int, seed: int) -> np.ndarray:
    """Circular block bootstrap indices, which keep short-term dependence."""
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(length / block))
    starts = rng.integers(0, length, (samples, blocks))
    return ((starts[:, :, None] + np.arange(block)) % length).reshape(samples, -1)[:, :length]


def sharpe_difference(
    candidate: pd.Series,
    baseline: pd.Series,
    block: int = 21,
    samples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap interval and two-sided p-value for the annual Sharpe ratio difference."""
    pair = np.column_stack([candidate.to_numpy(), baseline.to_numpy()])
    drawn = pair[block_indices(len(pair), block, samples, seed)]
    ratios = drawn.mean(axis=1) / drawn.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
    diffs = ratios[:, 0] - ratios[:, 1]
    observed = metrics.sharpe(candidate) - metrics.sharpe(baseline)
    # Centre the bootstrap distribution on zero to represent "no difference".
    extreme = np.sum(np.abs(diffs - observed) >= abs(observed))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "difference": observed,
        "low": float(low),
        "high": float(high),
        "p_value": float((extreme + 1) / (samples + 1)),
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    ordered = sorted(p_values, key=lambda name: p_values[name])
    adjusted, running = {}, 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def probabilistic_sharpe(excess: pd.Series, benchmark: float = 0.0) -> float:
    """
    Probability that the true Sharpe ratio exceeds a benchmark (Bailey, Lopez de Prado).

    The benchmark is a daily Sharpe ratio. Skewness and fat tails are accounted for.
    """
    observed = excess.mean() / excess.std()
    variance = 1 - skew(excess) * observed + (kurtosis(excess, fisher=False) - 1) / 4 * observed**2
    z = (observed - benchmark) * np.sqrt(len(excess) - 1) / np.sqrt(variance)
    return float(norm.cdf(z))


def deflated_sharpe(excess: pd.Series, trial_sharpes: np.ndarray) -> float:
    """Probabilistic Sharpe ratio against the best result expected from luck alone."""
    trials = len(trial_sharpes)
    if trials < 2:
        return probabilistic_sharpe(excess)
    expected_max = np.std(trial_sharpes, ddof=1) * (
        (1 - EULER) * norm.ppf(1 - 1 / trials) + EULER * norm.ppf(1 - 1 / (trials * np.e))
    )
    return probabilistic_sharpe(excess, float(expected_max))


def yearly_wins(candidate: pd.Series, baseline: pd.Series) -> tuple[int, int]:
    """Calendar years in which the candidate had the higher Sharpe ratio."""
    wins = total = 0
    for _, part in candidate.groupby(pd.DatetimeIndex(candidate.index).year):
        if len(part) < 60:
            continue
        total += 1
        wins += metrics.sharpe(part) > metrics.sharpe(baseline.loc[part.index])
    return int(wins), total


def label(row: pd.Series, alpha: float = 0.05) -> str:
    if row["Adjusted p"] < alpha:
        if row["Sharpe difference"] > 0:
            return "Better" if row["Difference at high cost"] > 0 else "Better only at low cost"
        return "Worse"
    return "Not proven"


def evaluate(
    results: Mapping[str, Result],
    rates: pd.Series | None = None,
    baseline: str = BASELINE,
    high_cost_bps: float = 50.0,
    samples: int = 2000,
) -> pd.DataFrame:
    """One row per strategy with the evidence for and against it."""
    if baseline not in results:
        raise ValueError(f"The results must include the baseline '{baseline}'.")
    excess = {n: metrics.excess_returns(r.returns, rates) for n, r in results.items()}
    daily = np.array([s.mean() / s.std() for s in excess.values()])
    costly = {
        n: metrics.sharpe(metrics.excess_returns(r.with_cost(high_cost_bps), rates))
        for n, r in results.items()
    }
    rows = {}
    for name, series in excess.items():
        row: dict[str, float | str] = {
            "Sharpe": metrics.sharpe(series),
            "Deflated Sharpe": deflated_sharpe(series, daily),
            "Turnover": results[name].annual_turnover,
        }
        if name != baseline:
            test = sharpe_difference(series, excess[baseline], samples=samples)
            wins, years = yearly_wins(series, excess[baseline])
            row |= {
                "Sharpe difference": test["difference"],
                "Low 95%": test["low"],
                "High 95%": test["high"],
                "p": test["p_value"],
                "Difference at high cost": costly[name] - costly[baseline],
                "Years ahead": f"{wins}/{years}",
            }
        rows[name] = row

    table = pd.DataFrame.from_dict(rows, orient="index")
    others = table.drop(index=baseline)
    table["Adjusted p"] = pd.Series(holm_adjust(others["p"].to_dict()))
    table["Verdict"] = [
        "Baseline" if name == baseline else label(row) for name, row in table.iterrows()
    ]
    return table.sort_values("Sharpe", ascending=False)


def conclusion(table: pd.DataFrame, baseline: str = BASELINE) -> str:
    """A plain sentence summary of the table."""
    others = table.drop(index=baseline)
    better = list(others.index[others["Verdict"] == "Better"])
    worse = list(others.index[others["Verdict"] == "Worse"])
    ahead = int((others["Sharpe difference"] > 0).sum())
    parts = [
        f"{ahead} of {len(others)} strategies had a higher Sharpe ratio than {baseline.lower()}."
    ]
    if better:
        parts.append(f"The evidence supports an improvement for: {', '.join(better)}.")
    else:
        parts.append("None of the improvements is statistically convincing.")
    if worse:
        parts.append(f"Convincingly worse: {', '.join(worse)}.")
    return " ".join(parts)
