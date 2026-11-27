"""Regenerate the README plots: uv run python scripts/make_report.py"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from portopt import data, estimators, optimize, risk, stability

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


def plot_stability():
    names = ["AAPL", "GOOG", "MSFT", "JNJ", "XOM", "TLT"]
    returns = data.calculate_returns(data.get_prices(names, "2015-01-01", "2026-01-01"))
    methods = [
        ("Sample estimates", "historical", "sample"),
        ("Shrunk estimates", "bayes_stein", "ledoit_wolf"),
    ]
    _, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for axis, (label, mean, cov) in zip(axes, methods, strict=True):
        weights = stability.rolling_weights(returns, mean, cov)
        turnover = stability.average_turnover(weights)
        axis.stackplot(weights.index, weights.to_numpy().T, labels=weights.columns)
        axis.set_title(f"{label}: {turnover:.1%} average turnover per quarter")
        print(f"{label}: turnover {turnover:.4f}")
    axes[0].legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save("weight_stability.png")


def main():
    prices = data.get_prices(["AAPL", "GOOG", "MSFT"], "2020-01-01", "2024-01-01")
    returns = data.calculate_returns(prices)
    mu, cov = estimators.estimate(returns, "historical", "sample")
    weights = optimize.max_sharpe(mu, cov)
    ret = optimize.portfolio_return(weights, mu)
    vol = optimize.portfolio_volatility(weights, cov)
    OUT.mkdir(parents=True, exist_ok=True)

    results, _ = optimize.random_portfolios(5000, mu, cov)
    plt.scatter(results[1], results[0], c=results[2], s=8)
    plt.colorbar(label="Sharpe ratio")
    plt.scatter(vol, ret, color="red", marker="*", s=200)
    frontier = optimize.efficient_frontier(mu, cov)
    plt.plot(frontier["volatility"], frontier["return"], color="black", label="Efficient frontier")
    plt.legend()
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Efficient frontier and random portfolios")
    save("efficient_frontier.png")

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
    plot_stability()


if __name__ == "__main__":
    main()
