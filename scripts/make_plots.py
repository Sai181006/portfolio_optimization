"""Regenerate the README plots: python -m scripts.make_plots"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import calculate_returns, get_stock_data
from src.monte_carlo import calculate_cvar, calculate_var, simulate_portfolio
from src.portfolio import (
    calculate_covariance_matrix,
    calculate_mean_returns,
    generate_random_portfolios,
    maximize_sharpe_ratio,
    portfolio_return,
    portfolio_volatility,
)

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def main():
    prices = get_stock_data(["AAPL", "GOOG", "MSFT"], "2020-01-01", "2024-01-01")
    returns = calculate_returns(prices)
    mu = calculate_mean_returns(returns)
    cov = calculate_covariance_matrix(returns)
    weights = maximize_sharpe_ratio(mu, cov)
    ret, vol = portfolio_return(weights, mu), portfolio_volatility(weights, cov)
    OUT.mkdir(parents=True, exist_ok=True)

    results, _ = generate_random_portfolios(5000, mu, cov)
    plt.scatter(results[1], results[0], c=results[2], s=8)
    plt.colorbar(label="Sharpe ratio")
    plt.scatter(vol, ret, color="red", marker="*", s=200)
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Random portfolios and maximum Sharpe")
    save("random_portfolios.png")

    paths = simulate_portfolio(100_000, ret, vol)
    plt.plot(paths[:, :200], linewidth=0.5, alpha=0.5)
    plt.xlabel("Trading day")
    plt.ylabel("Portfolio value")
    plt.title("Monte Carlo paths (200 of 5,000)")
    save("paths.png")

    plt.hist(paths[-1], bins=50, alpha=0.7)
    plt.axvline(100_000 - calculate_var(paths), color="red", linestyle="--", label="95% VaR")
    plt.axvline(100_000 - calculate_cvar(paths), color="black", linestyle=":", label="95% CVaR")
    plt.title("Value after 1 year")
    plt.legend()
    save("distribution.png")


if __name__ == "__main__":
    main()
