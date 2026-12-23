# Portfolio Optimization & Monte Carlo Risk Analysis

> For education only. This is not investment advice. Past performance does not predict future results.

![Web app demo](docs/images/demo.gif)

## Overview

This project implements Modern Portfolio Theory (Markowitz optimization) combined with Monte Carlo simulation to analyze portfolio risk and return.

The system:

- Computes the asset allocation with the highest Sharpe ratio
- Draws the efficient frontier, with random portfolios for comparison
- Offers shrinkage estimators, Black-Litterman returns and weight limits
- Simulates future portfolio value with Geometric Brownian Motion (GBM)
- Computes Value at Risk (VaR) and Conditional Value at Risk (CVaR)
- Backtests strategies walk-forward and tests whether any improvement is real

## Mathematical Framework

- Expected return: R_p = wᵀμ
- Volatility: σ_p = √(wᵀΣw)
- Sharpe ratio: (R_p - R_f) / σ_p, with a configurable risk-free rate R_f
- Optimization: maximize Sharpe with weights summing to 1 and 0 ≤ weight ≤ 1
- GBM: S(t+1) = S(t) · exp((μ - 0.5σ²)Δt + σ√Δt Z), with Z ~ N(0,1)
- VaR (95%): loss from the initial investment to the 5th percentile of final values
- CVaR (95%): average loss across the worst 5% of outcomes

## Does Optimization Beat Equal Weighting?

Seven strategies are tested out of sample from 2012 to 2026, with monthly rebalancing and
trading costs. Sharpe ratios:

| Strategy | Multi-asset ETFs | US sector ETFs | Large US stocks |
|---|---|---|---|
| Equal weight | 0.50 | 0.77 | **1.09** |
| Max Sharpe (shrunk) | **0.52** | 0.62 | 0.82 |
| Max Sharpe (sample) | 0.50 | 0.59 | 0.76 |
| Hierarchical risk parity | 0.30 | **0.80** | 0.98 |
| Risk parity | 0.43 | 0.78 | 1.06 |
| Minimum variance | 0.39 | 0.68 | 0.84 |
| Minimum CVaR | 0.30 | 0.63 | 0.78 |

**No strategy beat equal weighting by a statistically convincing margin in any group.**
Max Sharpe also traded roughly 8 to 16 times as much. Full tables, benchmarks and charts are
in [docs/RESULTS.md](docs/RESULTS.md).

The verdict combines a block bootstrap of the Sharpe difference, a Holm correction for
testing several strategies, a rerun at higher trading costs and a deflated Sharpe ratio.

Combinatorial purged cross-validation (`--cpcv`) adds a second view across 7 test paths.
Equal weight stayed ahead on every path for large stocks. For sector ETFs, hierarchical risk
parity led it on all 7, but only by 0.79 to 0.74 in median Sharpe and before trading costs.

```
uv run portopt backtest --tickers SPY,TLT,GLD,VNQ --cpcv --output results
```

## Risk Analysis

The `risk` command goes beyond a single GBM path:

- Simulates one year with multivariate normal, Student-t, block bootstrap and GARCH(1,1) models
- Checks one day VaR forecasts against real losses with the Kupiec and Christoffersen tests
- Replays the 2020 crash and the 2022 rate rises

```
uv run portopt risk --tickers SPY,TLT,GLD --strategy "Risk parity"
```

For an equal weight ETF portfolio, GARCH breached on 5.2% of days (5% expected) and clustered
the least, but no model passed both tests: losses still bunch together more than the forecasts
allow. Details are in [docs/RESULTS.md](docs/RESULTS.md#risk-models).

## Extras

All optional and off by default.

```
uv run portopt backtest --factors --explain --ml
```

- `--factors`: Fama-French five factor exposures and alpha for every strategy
- `--ml`: adds ridge and gradient boosting return forecasts, tested without look-ahead.
  Results are in [docs/ML_EXPERIMENT.md](docs/ML_EXPERIMENT.md)
- `--explain`: a plain-English summary written by fixed rules

To have a language model rephrase the summary, point these variables at any OpenAI-compatible
chat completions endpoint. Only summary statistics are sent. Answers containing unknown numbers
or advice are discarded.

```
PORTOPT_LLM_URL, PORTOPT_LLM_MODEL, PORTOPT_LLM_KEY
```

**Does machine learning help?** Not here. Across all three groups neither model beat equal
weighting, both forecast worse than a plain historical average, and turnover was several times
higher than for max Sharpe.

The whole argument is walked through in
[notebooks/research.ipynb](notebooks/research.ipynb).

## Estimating the Inputs

Optimizers amplify estimation errors, so every input has a more robust alternative.

| Input | Options |
|---|---|
| Expected returns | historical mean, Bayes-Stein shrinkage (default), equilibrium; Black-Litterman with your own views |
| Covariance | sample, Ledoit-Wolf shrinkage (default), OAS shrinkage |
| Risk-free rate | latest 3-month US Treasury bill from FRED, or your own value |

Black-Litterman views are yearly returns written as decimals:

```
uv run portopt run --returns black_litterman --view AAPL=0.12 --view MSFT=0.08
```

Rolling three year windows, rebalanced quarterly, show how much the optimal weights move:

![Weight stability](docs/images/weight_stability.png)

## Assumptions and Limitations

- The `run` command assumes log-normal returns with constant drift and volatility
- The `run` command is in-sample; use `backtest` for out-of-sample evidence
- Backtests use today's ticker lists, so stock picks carry survivorship bias
- No taxes, market impact or short selling; trading cost is a flat rate
- Simulations assume the past is informative; none can foresee a new kind of crisis
- Prices come from Yahoo Finance (through yfinance) or Tiingo's free plan. Both are for
  personal use, so do not set a Tiingo key on a public deployment
- Providers adjust past prices differently, so results can shift slightly between them.
  Set `PORTOPT_SOURCES=yahoo` to always use Yahoo Finance

## How to Run

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/Sai181006/portfolio_optimization.git
cd portfolio_optimization
uv sync
```

Command line:

```
uv run portopt run --tickers AAPL,GOOG,MSFT
```

Web app:

```
uv run streamlit run app.py
```

The app has tabs for allocation, the efficient frontier, backtesting and risk. It reads
market prices, your own price CSV, or built-in synthetic sample data.

## Price Data

Prices come from the first of these that works:

```mermaid
flowchart LR
  C["Saved today"] -->|no| T["Tiingo"]
  T -->|fails| Y["Yahoo Finance"]
  Y -->|fails| O["Older saved prices, marked with their last date"]
  O -->|none| E["Clear error"]
```

- One provider supplies every ticker, so differently adjusted series are never mixed
- A provider that fails three times in a row is skipped for five minutes
- A misspelled ticker is reported as an error, not treated as an outage
- Daily moves above 25% and gaps longer than a week are pointed out, never corrected
- The app, API and command line all say which source was used and how old the prices are

Tiingo is optional. Set `TIINGO_API_KEY` to a free key to switch it on. It covers US tickers
only here; others, such as `INFY.NS`, go straight to Yahoo Finance.

```
uv run portopt check-data --tickers SPY,TLT,GLD     # how often the two sources agree
PORTOPT_SOURCES=none uv run portopt run             # saved prices only, as in an outage
```

## Web API

```
uv run uvicorn portopt.api:app
```

| Endpoint | Returns |
|---|---|
| `POST /optimize` | maximum Sharpe weights, expected return and volatility |
| `POST /backtest` | metrics, verdict and conclusion |
| `GET /health` | service status |

Send either `tickers` or your own `prices`. Interactive documentation is at
`http://127.0.0.1:8000/docs`.

```json
{"tickers": ["SPY", "TLT", "GLD"], "start": "2018-01-01", "max_weight": 0.6}
```

The API has no authentication or rate limiting, so keep it on your own machine or put it
behind a gateway that adds both.

## Deployment

Docker:

```
docker build -t portopt .
docker run -p 8501:8501 portopt
```

Streamlit Community Cloud: create a new app from this repository and choose `app.py` as the
entry point.

## Development

```
uv run pytest
uv run ruff check .
uv run mypy
```

Tests use synthetic prices and run offline.

## Sample Output

![Efficient frontier](docs/images/efficient_frontier.png)
![Monte Carlo paths](docs/images/paths.png)
![Value distribution](docs/images/distribution.png)
