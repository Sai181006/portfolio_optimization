# Portfolio Optimization & Monte Carlo Risk Analysis

## Overview

This project implements Modern Portfolio Theory (Markowitz Optimization) combined with Monte Carlo simulation to analyze portfolio risk and return characteristics.

The system:

- Computes optimal asset allocation using Sharpe ratio maximization
- Generates the Efficient Frontier
- Simulates future portfolio value using Geometric Brownian Motion (GBM)
- Computes Value at Risk (VaR) and Conditional Value at Risk (CVaR)
- Visualizes risk distribution

---

## Mathematical Framework

### 1. Portfolio Expected Return

R_p = wᵀμ

Where:
- w = asset weights
- μ = mean annual returns vector

---

### 2. Portfolio Volatility

σ_p = √(wᵀΣw)

Where:
- Σ = covariance matrix

---

### 3. Sharpe Ratio

Sharpe = (R_p - R_f) / σ_p

We solve a constrained optimization problem to maximize the Sharpe ratio under:

- Sum of weights = 1
- 0 ≤ weight ≤ 1 (long-only)

---

### 4. Monte Carlo Simulation (GBM)

Future portfolio values are simulated using:

S(t+1) = S(t) * exp((μ - 0.5σ²)Δt + σ√Δt Z)

Where:
- Z ~ N(0,1)
- μ = expected return
- σ = volatility

---

### 5. Risk Metrics

Value at Risk (VaR):

The 5th percentile of final simulated portfolio values.

Conditional Value at Risk (CVaR):

The mean of the worst 5% outcomes.

---
## Key Takeaways

- Diversification reduces portfolio risk.
- Sharpe optimization shifts allocation toward assets with higher risk-adjusted returns.
- Monte Carlo simulation highlights downside risk beyond average return.
- VaR underestimates extreme tail risk
- CVaR provides deeper insight.

---
## Features

- Markowitz portfolio optimization
- Efficient Frontier visualization
- Monte Carlo simulation (5,000 paths)
- 95% VaR calculation
- 95% CVaR calculation
- Modular architecture (data, portfolio, simulation separated)

---

## Assumptions

- Returns are normally distributed
- Volatility and drift are constant over time
- No transaction costs
- No market impact
- No short selling (long-only portfolio)
- 252 trading days per year

---

## Limitations

- GBM does not model market jumps
- Volatility clustering is not modeled
- Historical mean return is assumed to persist
- Correlation structure assumed constant
- VaR does not capture extreme tail risk fully

---

## How to Run

1. Clone the repository
2. Create virtual environment:

    python -m venv .venv
    .venv\Scripts\activate

3. Install dependencies:

    pip install -r requirements.txt

4. Run:

    python main.py

