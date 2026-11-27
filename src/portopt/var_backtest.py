"""Check one-day Value at Risk forecasts against what actually happened."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

from portopt import scenarios

MODELS = ("historical", "normal", "student_t", "garch")


def forecast_var(
    series: pd.Series, model: str, confidence: float = 0.95, window: int = 504, refit: int = 21
) -> pd.Series:
    """Next day VaR (a positive loss), using only returns before each day."""
    if len(series) <= window:
        raise ValueError(f"Need more than {window} days of returns.")
    tail = 1 - confidence
    values = series.to_numpy()
    out = np.empty(len(values) - window)
    for i in range(window, len(values)):
        past = values[i - window : i]
        step = (i - window) % refit
        if model == "historical":
            quantile = np.quantile(past, tail)
        elif model == "normal":
            quantile = past.mean() + past.std(ddof=1) * stats.norm.ppf(tail)
        elif model == "student_t":
            if step == 0:
                df = scenarios.fit_degrees_of_freedom(pd.Series(past))
            scale = past.std(ddof=1) * np.sqrt((df - 2) / df)
            quantile = past.mean() + scale * stats.t.ppf(tail, df)
        elif model == "garch":
            if step == 0:
                fit = scenarios.fit_garch(pd.Series(past))
                p = fit.params
                shock = np.quantile(fit.std_resid.dropna(), tail)
                variance = float(fit.conditional_volatility.iloc[-1]) ** 2
                error = float(fit.resid.iloc[-1])
            else:
                error = values[i - 1] * 100 - p["mu"]
            variance = p["omega"] + p["alpha[1]"] * error**2 + p["beta[1]"] * variance
            quantile = (p["mu"] + np.sqrt(variance) * shock) / 100
        else:
            raise ValueError(f"Model must be one of: {', '.join(MODELS)}")
        out[i - window] = -quantile
    return pd.Series(out, index=series.index[window:])


def kupiec_test(breaches: np.ndarray, confidence: float = 0.95) -> float:
    """p-value that the share of breaches matches the VaR level."""
    n, x = len(breaches), int(np.sum(breaches))
    p = 1 - confidence
    observed = x / n
    statistic = -2 * (
        xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - observed) - xlogy(x, observed)
    )
    return float(stats.chi2.sf(max(statistic, 0), 1))


def christoffersen_test(breaches: np.ndarray) -> float:
    """p-value that a breach today says nothing about a breach tomorrow."""
    hits = np.asarray(breaches, dtype=int)
    counts = np.zeros((2, 2))
    np.add.at(counts, (hits[:-1], hits[1:]), 1)
    (n00, n01), (n10, n11) = counts
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(counts.sum(), 1)
    independent = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    dependent = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    return float(stats.chi2.sf(max(-2 * (independent - dependent), 0), 1))


def evaluate(
    series: pd.Series, confidence: float = 0.95, window: int = 504, models=MODELS
) -> pd.DataFrame:
    """One row per model: how often VaR was breached and whether that is acceptable."""
    rows = {}
    for model in models:
        var = forecast_var(series, model, confidence, window)
        breaches = (series.loc[var.index] < -var).to_numpy()
        coverage = kupiec_test(breaches, confidence)
        independence = christoffersen_test(breaches)
        rows[model] = {
            "Breaches": int(breaches.sum()),
            "Expected": round((1 - confidence) * len(breaches)),
            "Breach rate": float(breaches.mean()),
            "Coverage p": coverage,
            "Independence p": independence,
            "Result": "Pass" if min(coverage, independence) >= 0.05 else "Fail",
        }
    return pd.DataFrame.from_dict(rows, orient="index")
