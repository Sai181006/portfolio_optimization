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
| Equal weight | 0.46 | 85.3% | 14.9% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.38 | 78.0% | 135.3% | -0.08 | -0.56 | 0.39 | 0.748 | -0.16 | 9/14 | 0.883 | Not proven |
| ML boosting | 0.29 | 67.6% | 711.2% | -0.16 | -0.58 | 0.24 | 0.441 | -0.61 | 6/14 | 0.883 | Not proven |
| ML ridge | 0.08 | 37.0% | 611.8% | -0.38 | -0.71 | -0.02 | 0.038 | -0.72 | 3/14 | 0.114 | Not proven |

## US sector ETFs

**0 of 3 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Model | R squared vs historical mean | Rank correlation | Periods |
|---|---|---|---|
| ML ridge | -0.157 | -0.000 | 165 |
| ML boosting | -0.056 | 0.024 | 165 |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 0.75 | 98.7% | 14.6% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.59 | 95.0% | 202.2% | -0.16 | -0.43 | 0.09 | 0.222 | -0.26 | 6/14 | 0.249 | Not proven |
| ML ridge | 0.49 | 90.4% | 640.8% | -0.25 | -0.62 | 0.06 | 0.124 | -0.49 | 4/14 | 0.249 | Not proven |
| ML boosting | 0.45 | 87.2% | 800.8% | -0.30 | -0.64 | -0.02 | 0.058 | -0.61 | 3/14 | 0.175 | Not proven |

## Large US stocks

**0 of 3 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing. Convincingly worse: ML ridge.**

| Model | R squared vs historical mean | Rank correlation | Periods |
|---|---|---|---|
| ML ridge | -0.046 | 0.029 | 165 |
| ML boosting | -0.074 | -0.032 | 165 |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 1.08 | 99.8% | 22.8% | - | - | - | - | - | - | - | Baseline |
| Max Sharpe (shrunk) | 0.81 | 97.4% | 130.0% | -0.27 | -0.55 | -0.03 | 0.045 | -0.32 | 4/14 | 0.074 | Not proven |
| ML boosting | 0.71 | 93.9% | 661.0% | -0.37 | -0.71 | -0.02 | 0.037 | -0.63 | 2/14 | 0.074 | Not proven |
| ML ridge | 0.41 | 67.5% | 531.3% | -0.67 | -1.04 | -0.35 | 0.002 | -0.87 | 2/14 | 0.006 | Worse |
