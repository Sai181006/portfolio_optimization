# Using Portfolio Check-up

Everything beyond the [README](../README.md): commands, price sources, the API, settings and the
maths.

- [Command line](#command-line)
- [Load holdings from Zerodha](#load-holdings-from-zerodha)
- [Price data](#price-data)
- [Web API](#web-api)
- [Docker](#docker)
- [Strategy research](#strategy-research)
- [Estimating the inputs](#estimating-the-inputs)
- [Formulas](#formulas)
- [Assumptions and limitations](#assumptions-and-limitations)

## Command line

```
uv run portopt checkup holdings.csv --suffix .NS             # check your own holdings
uv run portopt run --tickers AAPL,GOOG,MSFT                  # best past return for the risk
uv run portopt backtest --tickers SPY,TLT,GLD,VNQ --cpcv     # test all seven strategies
uv run portopt risk --tickers SPY,TLT,GLD --strategy "Risk parity"
```

The holdings file needs a ticker and a quantity column. Average cost and purchase date are
optional.

## Load holdings from Zerodha

Optional, and only on your own computer. Your login happens on Zerodha's site. The app reads the
holdings once, then ends the session. It has no code that places orders.

1. Create a free Personal app at [developers.kite.trade](https://developers.kite.trade) with the
   redirect URL `http://127.0.0.1:8501/holdings`
2. Set `KITE_API_KEY` and `KITE_API_SECRET` in the terminal that starts the app. Never commit them
3. Open `http://127.0.0.1:8501/holdings` and choose **Load from Zerodha**

It is tested against a stand-in server and Zerodha's published sample data, not yet a real account.

## Price data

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
- If a holding misses up to five days, its last known price is used, and the app says so when that
  affects the latest day
- A price at least three times too high or low that is back within five days is ignored, and named
- Other daily moves above 25%, and gaps longer than a week, are pointed out and left as they are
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
| `POST /checkup` | value, risk share per holding, and the health check |
| `POST /rebalance` | trades, fees, tax estimate and whether the change is worth it |
| `POST /optimize` | maximum Sharpe weights, expected return and volatility |
| `POST /backtest` | metrics, verdict and conclusion |
| `POST /rebalance/jobs`, `POST /backtest/jobs` | a job ID at once, for the two slow endpoints |
| `GET /jobs/{id}` | `working`, `failed` or `done` with the answer. Kept for up to 15 minutes |
| `GET /health` | service status |
| `GET /metrics` | request times, shared tests and price sources, in Prometheus format |

```json
{"holdings": [{"ticker": "INFY.NS", "quantity": 10, "average_cost": 1450}, {"ticker": "GOLDBEES.NS", "quantity": 50}]}
```

`/optimize` and `/backtest` take either `tickers` or your own `prices`. Interactive documentation is at
`http://127.0.0.1:8000/docs`.

```json
{"tickers": ["SPY", "TLT", "GLD"], "start": "2018-01-01", "max_weight": 0.6}
```

The slow test runs in worker processes, and identical requests share one run. Set
`PORTOPT_WORKERS` to change how many (default: one per core, up to two; 0 saves memory). To
measure it on your machine:

```
uv run python scripts/load_test.py --users 8
uv run python scripts/load_test.py --users 8 --identical
```

The API has no authentication or rate limiting, so keep it on your own machine or put it
behind a gateway that adds both.

## Docker

```
docker build -t portopt .
docker run -p 8501:8501 portopt                                                 # web app
docker run -p 8000:8000 portopt uvicorn portopt.api:app --host 0.0.0.0          # API
```

## Strategy research

The verdict combines a block bootstrap of the Sharpe difference, a Holm correction for
testing several strategies, a rerun at higher trading costs and a deflated Sharpe ratio.

Combinatorial purged cross-validation (`--cpcv`) adds a second view across 7 test paths.
Equal weight stayed ahead on every path for large stocks. For sector ETFs, hierarchical risk
parity led it on all 7, but only by 0.79 to 0.74 in median Sharpe and before trading costs.

```
uv run portopt backtest --tickers SPY,TLT,GLD,VNQ --cpcv --output results
```

### Risk analysis

The `risk` command goes beyond a single GBM path:

- Simulates one year with multivariate normal, Student-t, block bootstrap and GARCH(1,1) models
- Checks one day VaR forecasts against real losses with the Kupiec and Christoffersen tests
- Replays past crises, including the 2020 crash and the 2022 rate rises

```
uv run portopt risk --tickers SPY,TLT,GLD --strategy "Risk parity"
```

For an equal weight ETF portfolio, GARCH breached on 5.2% of days (5% expected) and clustered
the least, but no model passed both tests: losses still bunch together more than the forecasts
allow. Details are in [RESULTS.md](RESULTS.md#risk-models).

### Extras

All optional and off by default.

```
uv run portopt backtest --factors --explain --ml
```

- `--factors`: Fama-French five factor exposures and alpha for every strategy
- `--ml`: adds ridge and gradient boosting return forecasts, tested without look-ahead.
  Results are in [ML_EXPERIMENT.md](ML_EXPERIMENT.md)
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
[notebooks/research.ipynb](../notebooks/research.ipynb).

## Estimating the inputs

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

![Weight stability](images/weight_stability.png)

## Formulas

- Expected return: R_p = wᵀμ
- Volatility: σ_p = √(wᵀΣw)
- Sharpe ratio: (R_p - R_f) / σ_p, with a configurable risk-free rate R_f
- Optimization: maximize Sharpe with weights summing to 1 and 0 ≤ weight ≤ 1
- GBM: S(t+1) = S(t) · exp((μ - 0.5σ²)Δt + σ√Δt Z), with Z ~ N(0,1)
- VaR (95%): loss from the initial investment to the 5th percentile of final values
- CVaR (95%): average loss across the worst 5% of outcomes

![Efficient frontier](images/efficient_frontier.png)
![Monte Carlo paths](images/paths.png)
![Value distribution](images/distribution.png)

## Assumptions and limitations

- The `run` command assumes log-normal returns with constant drift and volatility
- The `run` command is in-sample; use `backtest` for out-of-sample evidence
- Holdings are a snapshot. Dividends received and shares already sold are not included, so the
  yearly return is an estimate
- Crash estimates use past links with the market, which tend to strengthen in a real crash
- The tax estimate covers listed Indian shares, assumes no other sales that year and leaves
  out surcharge. It is not tax advice
- The rate for Indian cash is updated by hand in `rates.py`
- Backtests use today's ticker lists, so stock picks carry survivorship bias
- No taxes, market impact or short selling; trading cost is a flat rate
- Simulations assume the past is informative; none can foresee a new kind of crisis
- Prices come from Yahoo Finance (through yfinance) or Tiingo's free plan. Both are for
  personal use, so do not set a Tiingo key on a public deployment
- Providers adjust past prices differently, so results can shift slightly between them.
  Set `PORTOPT_SOURCES=yahoo` to always use Yahoo Finance
