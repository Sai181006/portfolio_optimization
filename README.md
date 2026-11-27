# Portfolio Optimization & Monte Carlo Risk Analysis

> For education only. This is not investment advice. Past performance does not predict future results.

## Overview

This project implements Modern Portfolio Theory (Markowitz optimization) combined with Monte Carlo simulation to analyze portfolio risk and return.

The system:

- Computes the asset allocation with the highest Sharpe ratio
- Draws the efficient frontier, with random portfolios for comparison
- Offers shrinkage estimators, Black-Litterman returns and weight limits
- Simulates future portfolio value with Geometric Brownian Motion (GBM)
- Computes Value at Risk (VaR) and Conditional Value at Risk (CVaR)

## Mathematical Framework

- Expected return: R_p = wᵀμ
- Volatility: σ_p = √(wᵀΣw)
- Sharpe ratio: (R_p - R_f) / σ_p, with a configurable risk-free rate R_f
- Optimization: maximize Sharpe with weights summing to 1 and 0 ≤ weight ≤ 1
- GBM: S(t+1) = S(t) · exp((μ - 0.5σ²)Δt + σ√Δt Z), with Z ~ N(0,1)
- VaR (95%): loss from the initial investment to the 5th percentile of final values
- CVaR (95%): average loss across the worst 5% of outcomes

## Estimating the Inputs

Optimizers amplify estimation errors, so every input has a more robust alternative.

| Input | Options |
|---|---|
| Expected returns | historical mean, Bayes-Stein shrinkage (default), equilibrium, Black-Litterman with views |
| Covariance | sample, Ledoit-Wolf shrinkage (default), OAS shrinkage |
| Risk-free rate | latest 3-month US Treasury bill from FRED, or your own value |

Rolling three year windows, rebalanced quarterly, show how much the optimal weights move:

![Weight stability](docs/images/weight_stability.png)

## Assumptions and Limitations

- Log returns are normally distributed; drift and volatility are constant
- Results are in-sample: weights are fitted and measured on the same data
- No transaction costs, market impact or short selling
- GBM does not model jumps or volatility clustering
- Price data comes from Yahoo Finance through yfinance, for personal use only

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
