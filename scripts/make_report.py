"""Regenerate the README plots: uv run python scripts/make_report.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from portopt import data, optimize, risk

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def main():
    prices = data.get_prices(["AAPL", "GOOG", "MSFT"], "2020-01-01", "2024-01-01")
    returns = data.calculate_returns(prices)
    mu = optimize.mean_returns(returns)
    cov = optimize.covariance_matrix(returns)
    weights = optimize.max_sharpe(mu, cov)
    ret = optimize.portfolio_return(weights, mu)
    vol = optimize.portfolio_volatility(weights, cov)
    OUT.mkdir(parents=True, exist_ok=True)

    results, _ = optimize.random_portfolios(5000, mu, cov)
    plt.scatter(results[1], results[0], c=results[2], s=8)
    plt.colorbar(label="Sharpe ratio")
    plt.scatter(vol, ret, color="red", marker="*", s=200)
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Random portfolios and maximum Sharpe")
    save("random_portfolios.png")

    paths = risk.simulate_gbm(100_000, ret, vol)
    plt.plot(paths[:, :200], linewidth=0.5, alpha=0.5)
    plt.xlabel("Trading day")
    plt.ylabel("Portfolio value")
    plt.title("Monte Carlo paths (200 of 5,000)")
    save("paths.png")

    plt.hist(paths[-1], bins=50, alpha=0.7)
    var = risk.value_at_risk(paths)
    cvar = risk.conditional_value_at_risk(paths)
    plt.axvline(100_000 - var, color="red", linestyle="--", label="95% VaR")
    plt.axvline(100_000 - cvar, color="black", linestyle=":", label="95% CVaR")
    plt.title("Value after 1 year")
    plt.legend()
    save("distribution.png")


if __name__ == "__main__":
    main()
