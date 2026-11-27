"""Rebuild and execute notebooks/research.ipynb: uv run python scripts/build_notebook.py"""

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "research.ipynb"

CELLS = [
    (
        "text",
        """# Does optimization beat equal weighting?

A walk through the question on eight ETFs covering stocks, bonds, gold, property and
commodities. For education only. Not investment advice.""",
    ),
    (
        "code",
        """import matplotlib.pyplot as plt
import pandas as pd

from portopt import cpcv, data, estimators, optimize, report, stability

TICKERS = "SPY,EFA,EEM,TLT,IEF,GLD,VNQ,DBC"
prices = data.get_prices(data.parse_tickers(TICKERS), "2010-01-01", "2026-11-01")
returns = data.calculate_returns(prices)
rates = report.rate_series(returns.index)
returns.shape""",
    ),
    (
        "text",
        """## 1. Optimizing on the past looks impressive

The efficient frontier below is fitted to the whole sample, so it knows the future of
every day inside it.""",
    ),
    (
        "code",
        """rate = float(rates.mean())
mu, cov = estimators.estimate(returns, "historical", "sample")
best = optimize.max_sharpe(mu, cov, rate)
frontier = optimize.efficient_frontier(mu, cov)
equal = pd.Series(1 / returns.shape[1], index=returns.columns)

plt.plot(frontier["volatility"], frontier["return"], label="Efficient frontier")
for label, weights, marker in (("Max Sharpe", best, "*"), ("Equal weight", equal, "o")):
    plt.scatter(
        optimize.portfolio_volatility(weights, cov),
        optimize.portfolio_return(weights, mu),
        marker=marker, s=150, label=label,
    )
plt.xlabel("Volatility")
plt.ylabel("Return")
plt.legend()
plt.show()
{
    "Max Sharpe": optimize.sharpe_ratio(best, mu, cov, rate),
    "Equal weight": optimize.sharpe_ratio(equal, mu, cov, rate),
}""",
    ),
    (
        "text",
        """## 2. The weights are unstable

Moving the estimation window changes the answer. Shrinkage helps, but only a little.""",
    ),
    (
        "code",
        """for label, mean, covariance in (
    ("Sample", "historical", "sample"),
    ("Shrunk", "bayes_stein", "ledoit_wolf"),
):
    weights = stability.rolling_weights(returns, mean, covariance)
    plt.figure(figsize=(9, 3))
    plt.stackplot(weights.index, weights.to_numpy().T, labels=weights.columns)
    plt.title(f"{label}: {stability.average_turnover(weights):.1%} turnover per quarter")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.show()""",
    ),
    (
        "text",
        """## 3. Out of sample

Weights now use only earlier data, trading costs apply, and each difference from equal
weight is tested.""",
    ),
    (
        "code",
        """study = report.run_study(returns, rates)
report.growth_figure(study.results, "Out-of-sample growth")
plt.show()
print(study.conclusion)
report.format_table(study.metrics)""",
    ),
    ("code", """report.format_table(study.verdict)"""),
    (
        "text",
        """## 4. Is the ranking robust?

Combinatorial purged cross-validation gives several test paths instead of one. It
ignores costs and also trains on later data, so read it as a robustness check.""",
    ),
    ("code", """cpcv.evaluate(returns, rates=rates)"""),
    (
        "text",
        """## What to take away

Compare the first section with the third. An advantage measured on the fitting data is
not evidence. The verdict table shows how much of it survives on unseen data.""",
    ),
]


def main():
    cells = [
        new_markdown_cell(source) if kind == "text" else new_code_cell(source)
        for kind, source in CELLS
    ]
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number}"
    notebook = new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    NotebookClient(notebook, timeout=900, record_timing=False).execute()
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = [o for o in cell.outputs if o.get("name") != "stderr"]
    OUT.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, OUT)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            text = output.get("text") or output.get("data", {}).get("text/plain")
            if text:
                print(text, end="\n\n")


if __name__ == "__main__":
    main()
