"""Rebuild docs/RESULTS.md and its plots: uv run python scripts/run_study.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from portopt import cpcv, data, report, scenarios, var_backtest
from portopt.strategies import STRATEGIES

DOCS = Path(__file__).resolve().parents[1] / "docs"
START, END = "2010-01-01", "2026-11-01"
UNIVERSES = {
    "Multi-asset ETFs": "SPY,EFA,EEM,TLT,IEF,GLD,VNQ,DBC",
    "US sector ETFs": "XLB,XLE,XLF,XLI,XLK,XLP,XLU,XLV,XLY",
    "Large US stocks": "AAPL,MSFT,GOOG,JNJ,XOM,JPM,PG,WMT",
}
BENCHMARKS = {"SPY": {"SPY": 1.0}, "60/40 SPY/AGG": {"SPY": 0.6, "AGG": 0.4}}
INTRO = f"""# Out-of-Sample Results

Data from {START} to {END}. Weights are estimated on the previous 504 trading days,
rebalanced monthly, and charged 10 basis points per unit traded. Sharpe ratios are in
excess of the 3-month US Treasury bill. This is not investment advice.

## How to read the verdict

- **Better**: higher Sharpe than equal weight, adjusted p-value below 0.05, and still
  ahead when trading costs 50 basis points
- **Worse**: lower Sharpe with adjusted p-value below 0.05
- **Not proven**: the difference could plausibly be luck
- p-values come from a 21-day block bootstrap with a Holm correction
- Deflated Sharpe: probability of real skill after allowing for the number of
  strategies tried
- Cross-validation holds out every pair of 8 periods in turn, giving 7 test paths. It
  ignores trading costs and trains on data from before and after each test period, so
  it shows robustness and not a tradable record
"""


def risk_section():
    name = "Multi-asset ETFs"
    returns = data.calculate_returns(
        data.get_prices(data.parse_tickers(UNIVERSES[name]), START, END)
    )
    weights = STRATEGIES["Equal weight"](returns, 0.0)
    outlook = report.risk_table(returns, weights, 100_000)
    outlook = outlook.map("{:,.0f}".format)
    accuracy = report.format_table(
        var_backtest.evaluate(scenarios.portfolio_series(returns, weights))
    )
    stress = scenarios.stress_test(returns, weights).map("{:.1%}".format)
    print(outlook.to_string(), accuracy.to_string(), stress.to_string(), sep="\n")
    return [
        "## Risk Models",
        "",
        f"Equal weight portfolio of the {name.lower()}, starting value 100,000.",
        "",
        "### One year outlook",
        "",
        report.to_markdown(outlook, "Method"),
        "",
        "### Accuracy of one day 95% VaR",
        "",
        "A model passes when both the number of breaches (Kupiec test) and their spacing",
        "(Christoffersen test) are consistent with the forecast.",
        "",
        report.to_markdown(accuracy, "Model"),
        "",
        "### Stress periods",
        "",
        report.to_markdown(stress, "Period"),
        "",
    ]


def main():
    text = [INTRO]
    benchmark_returns = data.calculate_returns(data.get_prices(["SPY", "AGG"], START, END))
    for number, (name, tickers) in enumerate(UNIVERSES.items(), start=1):
        names = data.parse_tickers(tickers)
        returns = data.calculate_returns(data.get_prices(names, START, END))
        risk_free = report.rate_series(returns.index)
        study = report.run_study(returns, risk_free)
        table = report.add_benchmarks(study, benchmark_returns, risk_free, BENCHMARKS)
        figure = report.growth_figure(study.results, f"{name}: out-of-sample growth")
        figure.savefig(DOCS / "images" / f"backtest_{number}.png", dpi=110)
        plt.close(figure)
        first = next(iter(study.results.values())).returns.index[0]
        text += [
            f"## {name}",
            "",
            f"Assets: {', '.join(names)}. Test period starts {first:%Y-%m-%d}.",
            "",
            f"**{study.conclusion}**",
            "",
            report.to_markdown(report.format_table(table)),
            "",
            report.to_markdown(report.format_table(study.verdict)),
            "",
            f"![{name}](images/backtest_{number}.png)",
            "",
        ]
        paths = cpcv.evaluate(returns, rates=risk_free)
        shown = paths.astype(object)
        for column in ("Median Sharpe", "Lowest", "Highest"):
            shown[column] = paths[column].map("{:.2f}".format)
        text += [
            "### Combinatorial purged cross-validation",
            "",
            report.to_markdown(shown),
            "",
        ]
        print(shown.to_string())
        if name == "Large US stocks":
            text += [
                "These companies were picked knowing they survived and grew, so their",
                "returns are flattered by hindsight.",
                "",
            ]
        print(name, "| fallbacks:", sum(r.fallbacks for r in study.results.values()))
        print(study.conclusion)
        print(report.format_table(table).to_string())
        print(report.format_table(study.verdict).to_string())
    text += risk_section()
    (DOCS / "RESULTS.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
