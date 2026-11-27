# Does Machine Learning Help?

Two models forecast each asset's next 21 day return from momentum and volatility. The
forecasts feed a maximum Sharpe optimizer, which is tested like every other strategy:
2010-01-01 to 2026-11-01, a 756 day training window, monthly rebalancing and 10 basis point
costs. Training targets always end before the period being predicted.

Settings were fixed before the test and not tuned on its results.

**R squared vs historical mean** compares forecast errors with those of a plain average.
Zero or below means the model adds nothing.

## Multi-asset ETFs

**0 of 3 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Model | R squared vs historical mean | Rank correlation | Periods |
|---|---|---|---|
| ML ridge | -0.092 | -0.031 | 165 |
| ML boosting | -0.103 | -0.007 | 165 |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 0.46 | 87.1% | 14.9% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.37 | 79.4% | 129.6% | -0.09 | -0.57 | 0.38 | 0.718 | -0.17 | 9/14 | 0.842 | Not proven |
| ML boosting | 0.28 | 69.2% | 745.9% | -0.17 | -0.60 | 0.23 | 0.421 | -0.63 | 7/14 | 0.842 | Not proven |
| ML ridge | 0.13 | 46.8% | 628.9% | -0.33 | -0.70 | 0.04 | 0.076 | -0.65 | 4/14 | 0.229 | Not proven |

## US sector ETFs

**0 of 3 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Model | R squared vs historical mean | Rank correlation | Periods |
|---|---|---|---|
| ML ridge | -0.157 | -0.000 | 165 |
| ML boosting | -0.056 | 0.023 | 165 |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 0.75 | 98.6% | 14.6% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.59 | 94.7% | 202.2% | -0.16 | -0.43 | 0.09 | 0.222 | -0.26 | 6/14 | 0.222 | Not proven |
| ML boosting | 0.46 | 87.3% | 794.6% | -0.29 | -0.63 | -0.01 | 0.062 | -0.60 | 3/14 | 0.187 | Not proven |
| ML ridge | 0.45 | 86.7% | 623.0% | -0.30 | -0.66 | 0.01 | 0.080 | -0.52 | 5/14 | 0.187 | Not proven |

## Large US stocks

**0 of 3 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing. Convincingly worse: ML ridge.**

| Model | R squared vs historical mean | Rank correlation | Periods |
|---|---|---|---|
| ML ridge | -0.046 | 0.029 | 165 |
| ML boosting | -0.074 | -0.033 | 165 |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 1.08 | 99.8% | 22.8% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.81 | 97.4% | 130.0% | -0.27 | -0.55 | -0.03 | 0.045 | -0.32 | 4/14 | 0.072 | Not proven |
| ML boosting | 0.71 | 93.8% | 661.4% | -0.37 | -0.71 | -0.03 | 0.036 | -0.63 | 2/14 | 0.072 | Not proven |
| ML ridge | 0.41 | 67.5% | 531.3% | -0.67 | -1.04 | -0.35 | 0.002 | -0.87 | 2/14 | 0.006 | Worse |
