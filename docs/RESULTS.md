# Out-of-Sample Results

Data from 2010-01-01 to 2026-11-01. Weights are estimated on the previous 504 trading days,
rebalanced monthly, and charged 10 basis points per unit traded. Sharpe ratios are in
excess of the 3-month US Treasury bill. This is not investment advice.

> These figures were produced before a fix to the two Max Sharpe strategies. When no asset
> was expected to beat cash they used to pick the most volatile one; they now hold the
> lowest risk mix. Run `uv run python scripts/run_study.py` to refresh the tables. The
> verdicts for the other strategies do not depend on this.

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

## Multi-asset ETFs

Assets: SPY, EFA, EEM, TLT, IEF, GLD, VNQ, DBC. Test period starts 2012-01-04.

**2 of 6 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Daily CVaR 95% |
|---|---|---|---|---|---|---|---|
| Max Sharpe (shrunk) | 7.0% | 11.1% | 0.52 | 0.71 | -27.0% | 0.26 | 1.8% |
| Max Sharpe (sample) | 7.0% | 11.3% | 0.50 | 0.68 | -26.7% | 0.26 | 1.8% |
| Equal weight | 6.2% | 9.6% | 0.50 | 0.69 | -20.7% | 0.30 | 1.4% |
| Risk parity | 4.7% | 7.4% | 0.43 | 0.60 | -20.3% | 0.23 | 1.1% |
| Minimum variance | 3.7% | 5.3% | 0.39 | 0.54 | -16.5% | 0.22 | 0.8% |
| Hierarchical risk parity | 3.5% | 6.5% | 0.30 | 0.42 | -18.5% | 0.19 | 1.0% |
| Minimum CVaR | 3.2% | 5.4% | 0.30 | 0.41 | -17.2% | 0.19 | 0.8% |
| SPY | 14.7% | 16.5% | 0.81 | 1.15 | -33.7% | 0.44 | 2.5% |
| 60/40 SPY/AGG | 9.6% | 10.1% | 0.79 | 1.11 | -21.6% | 0.44 | 1.5% |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Max Sharpe (shrunk) | 0.52 | 92.9% | 137.4% | 0.02 | -0.49 | 0.48 | 0.944 | -0.07 | 10/15 | 1.000 | Not proven |
| Max Sharpe (sample) | 0.50 | 92.1% | 156.4% | 0.00 | -0.51 | 0.45 | 0.993 | -0.10 | 10/15 | 1.000 | Not proven |
| Equal weight | 0.50 | 91.9% | 14.9% | - | - | - | - | - | - | - | Baseline |
| Risk parity | 0.43 | 87.5% | 16.6% | -0.07 | -0.24 | 0.10 | 0.429 | -0.07 | 6/15 | 1.000 | Not proven |
| Minimum variance | 0.39 | 83.6% | 18.6% | -0.11 | -0.44 | 0.20 | 0.500 | -0.13 | 8/15 | 1.000 | Not proven |
| Hierarchical risk parity | 0.30 | 74.4% | 20.2% | -0.20 | -0.52 | 0.11 | 0.210 | -0.21 | 3/15 | 1.000 | Not proven |
| Minimum CVaR | 0.30 | 73.8% | 30.2% | -0.20 | -0.58 | 0.14 | 0.280 | -0.24 | 7/15 | 1.000 | Not proven |

![Multi-asset ETFs](images/backtest_1.png)

### Combinatorial purged cross-validation

| Strategy | Median Sharpe | Lowest | Highest | Paths ahead |
|---|---|---|---|---|
| Max Sharpe (sample) | 0.58 | 0.47 | 0.72 | 4/7 |
| Equal weight | 0.57 | 0.57 | 0.57 | - |
| Risk parity | 0.56 | 0.56 | 0.58 | 1/7 |
| Minimum variance | 0.56 | 0.52 | 0.57 | 1/7 |
| Max Sharpe (shrunk) | 0.56 | 0.47 | 0.74 | 3/7 |
| Minimum CVaR | 0.51 | 0.45 | 0.57 | 1/7 |
| Hierarchical risk parity | 0.49 | 0.48 | 0.51 | 0/7 |

## US sector ETFs

Assets: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY. Test period starts 2012-01-04.

**2 of 6 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Daily CVaR 95% |
|---|---|---|---|---|---|---|---|
| Hierarchical risk parity | 13.1% | 14.5% | 0.80 | 1.14 | -33.2% | 0.39 | 2.1% |
| Risk parity | 12.9% | 14.9% | 0.78 | 1.09 | -35.9% | 0.36 | 2.2% |
| Equal weight | 13.4% | 15.6% | 0.77 | 1.09 | -36.7% | 0.36 | 2.3% |
| Minimum variance | 10.5% | 13.5% | 0.68 | 0.95 | -34.6% | 0.30 | 1.9% |
| Minimum CVaR | 9.8% | 13.6% | 0.63 | 0.89 | -32.8% | 0.30 | 1.9% |
| Max Sharpe (shrunk) | 10.8% | 15.8% | 0.62 | 0.89 | -34.5% | 0.31 | 2.3% |
| Max Sharpe (sample) | 11.5% | 18.5% | 0.59 | 0.83 | -34.5% | 0.33 | 2.8% |
| SPY | 14.7% | 16.5% | 0.81 | 1.15 | -33.7% | 0.44 | 2.5% |
| 60/40 SPY/AGG | 9.6% | 10.1% | 0.79 | 1.11 | -21.6% | 0.44 | 1.5% |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Hierarchical risk parity | 0.80 | 99.5% | 30.1% | 0.03 | -0.08 | 0.13 | 0.541 | 0.02 | 9/15 | 1.000 | Not proven |
| Risk parity | 0.78 | 99.3% | 15.3% | 0.00 | -0.05 | 0.05 | 0.956 | 0.00 | 9/15 | 1.000 | Not proven |
| Equal weight | 0.77 | 99.3% | 14.3% | - | - | - | - | - | - | - | Baseline |
| Minimum variance | 0.68 | 98.3% | 43.7% | -0.10 | -0.36 | 0.16 | 0.456 | -0.11 | 6/15 | 1.000 | Not proven |
| Minimum CVaR | 0.63 | 97.4% | 86.5% | -0.14 | -0.44 | 0.13 | 0.310 | -0.19 | 4/15 | 1.000 | Not proven |
| Max Sharpe (shrunk) | 0.62 | 97.2% | 202.6% | -0.15 | -0.44 | 0.10 | 0.272 | -0.25 | 5/15 | 1.000 | Not proven |
| Max Sharpe (sample) | 0.59 | 96.3% | 224.5% | -0.19 | -0.54 | 0.11 | 0.243 | -0.28 | 6/15 | 1.000 | Not proven |

![US sector ETFs](images/backtest_2.png)

### Combinatorial purged cross-validation

| Strategy | Median Sharpe | Lowest | Highest | Paths ahead |
|---|---|---|---|---|
| Hierarchical risk parity | 0.79 | 0.78 | 0.80 | 7/7 |
| Max Sharpe (shrunk) | 0.75 | 0.70 | 0.80 | 5/7 |
| Risk parity | 0.75 | 0.75 | 0.75 | 7/7 |
| Max Sharpe (sample) | 0.74 | 0.67 | 0.81 | 5/7 |
| Equal weight | 0.74 | 0.74 | 0.74 | - |
| Minimum variance | 0.73 | 0.72 | 0.75 | 3/7 |
| Minimum CVaR | 0.72 | 0.71 | 0.73 | 0/7 |

## Large US stocks

Assets: AAPL, MSFT, GOOG, JNJ, XOM, JPM, PG, WMT. Test period starts 2012-01-04.

**0 of 6 strategies had a higher Sharpe ratio than equal weight. None of the improvements is statistically convincing.**

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | Daily CVaR 95% |
|---|---|---|---|---|---|---|---|
| Equal weight | 18.9% | 15.4% | 1.09 | 1.58 | -28.9% | 0.65 | 2.2% |
| Risk parity | 17.4% | 14.6% | 1.06 | 1.53 | -27.6% | 0.63 | 2.1% |
| Hierarchical risk parity | 15.6% | 14.1% | 0.98 | 1.41 | -26.9% | 0.58 | 2.0% |
| Minimum variance | 13.2% | 13.8% | 0.84 | 1.22 | -25.4% | 0.52 | 2.0% |
| Max Sharpe (shrunk) | 15.3% | 17.1% | 0.82 | 1.20 | -24.1% | 0.64 | 2.4% |
| Minimum CVaR | 12.5% | 14.2% | 0.78 | 1.15 | -21.2% | 0.59 | 2.0% |
| Max Sharpe (sample) | 16.0% | 20.0% | 0.76 | 1.11 | -25.5% | 0.63 | 2.9% |
| SPY | 14.7% | 16.5% | 0.81 | 1.15 | -33.7% | 0.44 | 2.5% |
| 60/40 SPY/AGG | 9.6% | 10.1% | 0.79 | 1.11 | -21.6% | 0.44 | 1.5% |

| Strategy | Sharpe | Deflated Sharpe | Turnover | Sharpe difference | Low 95% | High 95% | p | Difference at high cost | Years ahead | Adjusted p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight | 1.09 | 100.0% | 22.9% | - | - | - | - | - | - | - | Baseline |
| Risk parity | 1.06 | 100.0% | 23.3% | -0.03 | -0.11 | 0.04 | 0.362 | -0.04 | 9/15 | 0.362 | Not proven |
| Hierarchical risk parity | 0.98 | 99.9% | 30.1% | -0.11 | -0.26 | 0.02 | 0.116 | -0.12 | 4/15 | 0.362 | Not proven |
| Minimum variance | 0.84 | 99.4% | 41.2% | -0.25 | -0.53 | 0.01 | 0.075 | -0.26 | 3/15 | 0.362 | Not proven |
| Max Sharpe (shrunk) | 0.82 | 99.3% | 183.0% | -0.27 | -0.59 | -0.00 | 0.072 | -0.34 | 4/15 | 0.362 | Not proven |
| Minimum CVaR | 0.78 | 98.9% | 92.8% | -0.31 | -0.67 | 0.00 | 0.076 | -0.35 | 3/15 | 0.362 | Not proven |
| Max Sharpe (sample) | 0.76 | 98.6% | 195.5% | -0.33 | -0.70 | -0.02 | 0.057 | -0.40 | 4/15 | 0.342 | Not proven |

![Large US stocks](images/backtest_3.png)

### Combinatorial purged cross-validation

| Strategy | Median Sharpe | Lowest | Highest | Paths ahead |
|---|---|---|---|---|
| Equal weight | 1.02 | 1.02 | 1.02 | - |
| Risk parity | 1.01 | 1.01 | 1.01 | 0/7 |
| Hierarchical risk parity | 0.98 | 0.98 | 0.98 | 0/7 |
| Minimum variance | 0.89 | 0.87 | 0.89 | 0/7 |
| Max Sharpe (shrunk) | 0.85 | 0.82 | 0.92 | 0/7 |
| Minimum CVaR | 0.85 | 0.81 | 0.86 | 0/7 |
| Max Sharpe (sample) | 0.83 | 0.74 | 0.91 | 0/7 |

These companies were picked knowing they survived and grew, so their
returns are flattered by hindsight.

## Risk Models

Equal weight portfolio of the multi-asset etfs, starting value 100,000.

### One year outlook

| Method | Median value | 95% VaR | 95% CVaR | 99% VaR | 99% CVaR |
|---|---|---|---|---|---|
| normal | 107,146 | 9,727 | 13,304 | 15,683 | 18,638 |
| student_t | 107,161 | 9,675 | 13,244 | 16,064 | 18,666 |
| bootstrap | 107,308 | 9,319 | 14,005 | 17,079 | 20,941 |
| garch | 106,067 | 11,674 | 18,203 | 22,297 | 28,575 |

### Accuracy of one day 95% VaR

A model passes when both the number of breaches (Kupiec test) and their spacing
(Christoffersen test) are consistent with the forecast.

| Model | Breaches | Expected | Breach rate | Coverage p | Independence p | Result |
|---|---|---|---|---|---|---|
| historical | 183 | 186 | 4.9% | 0.798 | 0.000 | Fail |
| normal | 160 | 186 | 4.3% | 0.042 | 0.000 | Fail |
| student_t | 242 | 186 | 6.5% | 0.000 | 0.000 | Fail |
| garch | 194 | 186 | 5.2% | 0.570 | 0.033 | Fail |

### Stress periods

| Period | Return | Max drawdown | Worst day |
|---|---|---|---|
| COVID crash 2020 | -19.5% | -20.4% | -6.2% |
| Rate rises 2022 | -18.9% | -19.2% | -3.0% |
