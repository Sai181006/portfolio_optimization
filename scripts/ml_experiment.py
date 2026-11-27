"""Rebuild docs/ML_EXPERIMENT.md: uv run python scripts/ml_experiment.py"""

import pandas as pd
from run_study import DOCS, END, START, UNIVERSES

from portopt import data, forecast, report
from portopt.strategies import BASELINE, STRATEGIES

WINDOW = 756
INTRO = f"""# Does Machine Learning Help?

Two models forecast each asset's next 21 day return from momentum and volatility. The
forecasts feed a maximum Sharpe optimizer, which is tested like every other strategy:
{START} to {END}, a {WINDOW} day training window, monthly rebalancing and 10 basis point
costs. Training targets always end before the period being predicted.

Settings were fixed before the test and not tuned on its results.

**R squared vs historical mean** compares forecast errors with those of a plain average.
Zero or below means the model adds nothing.
"""


def main():
    text = [INTRO]
    chosen = {name: STRATEGIES[name] for name in (BASELINE, "Max Sharpe (shrunk)")}
    chosen |= {name: forecast.ml_strategy(model) for name, model in forecast.MODELS.items()}
    for name, tickers in UNIVERSES.items():
        returns = data.calculate_returns(data.get_prices(data.parse_tickers(tickers), START, END))
        study = report.run_study(returns, report.rate_series(returns.index), chosen, window=WINDOW)
        skill = pd.DataFrame.from_dict(
            {
                model: forecast.forecast_skill(returns, factory, WINDOW)
                for model, factory in forecast.MODELS.items()
            },
            orient="index",
        )
        shown = skill.astype(object)
        for column in ("R squared vs historical mean", "Rank correlation"):
            shown[column] = skill[column].map("{:.3f}".format)
        shown["Periods"] = skill["Periods"].astype(int)
        verdict = report.format_table(study.verdict)
        text += [
            f"## {name}",
            "",
            f"**{study.conclusion}**",
            "",
            report.to_markdown(shown, "Model"),
            "",
            report.to_markdown(verdict),
            "",
        ]
        print(name, study.conclusion, shown.to_string(), verdict.to_string(), sep="\n")
    (DOCS / "ML_EXPERIMENT.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
