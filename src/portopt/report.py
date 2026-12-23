"""Bundle a backtest, its metrics and its verdict, and write them to disk."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from portopt import backtest, jobs, metrics, rates, risk, scenarios, verdict
from portopt.strategies import BASELINE, STRATEGIES, Strategy

PERCENT = (
    "Breach rate",
    "CAGR",
    "Volatility",
    "Max drawdown",
    "Daily CVaR 95%",
    "Turnover",
    "Deflated Sharpe",
)
TEXT = ("Verdict", "Years ahead", "Breaches", "Expected", "Result")
P_VALUES = ("p", "Adjusted p", "Coverage p", "Independence p")


@dataclass
class Study:
    results: dict[str, backtest.Result]
    metrics: pd.DataFrame
    verdict: pd.DataFrame
    conclusion: str


def rate_series(index: pd.Index, fixed: float | None = None) -> pd.Series:
    """A constant rate if given, otherwise historical Treasury bill rates."""
    if fixed is not None:
        return pd.Series(fixed, index=index)
    history = rates.treasury_bill_rates()
    return history.reindex(history.index.union(index)).ffill().reindex(index).fillna(0.0)


def run_study(
    returns: pd.DataFrame,
    risk_free: pd.Series,
    strategies: Mapping[str, Strategy] | None = None,
    samples: int = 2000,
    baseline: str = BASELINE,
    **settings,
) -> Study:
    results = backtest.run_all(returns, strategies, rates=risk_free, **settings)
    table = pd.DataFrame.from_dict(
        {name: metrics.summary(r.returns, risk_free) for name, r in results.items()},
        orient="index",
    ).sort_values("Sharpe", ascending=False)
    judged = verdict.evaluate(results, risk_free, baseline, samples=samples)
    return Study(results, table, judged, verdict.conclusion(judged, baseline))


def _run_named(
    returns: pd.DataFrame, risk_free: pd.Series, names: tuple[str, ...], window: int, cost: float
) -> Study:
    """Strategies are looked up by name, because functions cannot be sent to a worker."""
    chosen = {name: STRATEGIES[name] for name in names}
    return run_study(returns, risk_free, chosen, window=window, cost_bps=cost)


def work(
    returns: pd.DataFrame, risk_free: pd.Series, names: tuple[str, ...], window: int, cost: float
) -> jobs.Work:
    """A study of built-in strategies, ready to run in a worker."""
    arguments = (returns, risk_free, names, window, float(cost))
    return jobs.Work(jobs.fingerprint("study", *arguments), _run_named, arguments)


def add_benchmarks(
    study: Study,
    benchmark_returns: pd.DataFrame,
    risk_free: pd.Series,
    benchmarks: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """The metrics table with fixed-weight benchmarks appended."""
    index = next(iter(study.results.values())).returns.index
    rows = {}
    for name, weights in benchmarks.items():
        result = backtest.benchmark(benchmark_returns, weights, index, rates=risk_free)
        rows[name] = metrics.summary(result.returns, risk_free)
    return pd.concat([study.metrics, pd.DataFrame.from_dict(rows, orient="index")])


def risk_table(returns: pd.DataFrame, weights: pd.Series, investment: float) -> pd.DataFrame:
    """One year VaR and CVaR under every simulation method."""
    rows = {}
    for method in scenarios.METHODS:
        values = scenarios.simulate_values(returns, weights, investment, method=method)
        rows[method] = {
            "Median value": float(pd.Series(values[-1]).median()),
            "95% VaR": risk.value_at_risk(values),
            "95% CVaR": risk.conditional_value_at_risk(values),
            "99% VaR": risk.value_at_risk(values, 0.99),
            "99% CVaR": risk.conditional_value_at_risk(values, 0.99),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Readable text version of a metrics or verdict table."""
    shown = table.astype(object).copy()
    for column in table.columns:
        if column in TEXT:
            shown[column] = table[column].fillna("-")
            continue
        style = "{:.1%}" if column in PERCENT else "{:.3f}" if column in P_VALUES else "{:.2f}"
        shown[column] = [style.format(v) if pd.notna(v) else "-" for v in table[column]]
    return shown


def to_markdown(table: pd.DataFrame, first: str = "Strategy") -> str:
    lines = [f"| {first} | " + " | ".join(table.columns) + " |"]
    lines.append("|---" * (len(table.columns) + 1) + "|")
    for name, row in table.iterrows():
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def growth_figure(results: Mapping[str, backtest.Result], title: str) -> Figure:
    figure, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for name, result in results.items():
        wealth = (1 + result.returns).cumprod()
        top.plot(wealth.index, wealth, label=name, linewidth=1)
        bottom.plot(wealth.index, metrics.drawdown(result.returns), linewidth=0.8)
    top.set_title(title)
    top.set_ylabel("Growth of 1")
    top.legend(fontsize=8)
    bottom.set_ylabel("Drawdown")
    figure.tight_layout()
    return figure


def save(study: Study, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    study.metrics.to_csv(folder / "metrics.csv")
    study.verdict.to_csv(folder / "verdict.csv")
    pd.DataFrame({n: r.returns for n, r in study.results.items()}).to_csv(folder / "returns.csv")
    figure = growth_figure(study.results, "Out-of-sample growth")
    figure.savefig(folder / "growth.png", dpi=120)
    plt.close(figure)
