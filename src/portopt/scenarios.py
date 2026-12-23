"""Multi-asset simulation and historical stress periods.

Every method simulates daily returns for a portfolio held at constant weights.
"""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats

from portopt import metrics

TRADING_DAYS = 252
METHODS = ("normal", "student_t", "bootstrap", "garch")
STRESS_PERIODS = {
    "Financial crisis 2007-09": ("2007-10-09", "2009-03-09"),
    "Late 2018 sell-off": ("2018-09-20", "2018-12-24"),
    "COVID crash 2020": ("2020-02-19", "2020-03-23"),
    "Rate rises 2022": ("2022-01-03", "2022-10-12"),
    "India correction 2024-25": ("2024-09-26", "2025-03-04"),
    "Tariff sell-off 2025": ("2025-04-02", "2025-04-08"),
}


def portfolio_series(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    return returns[weights.index] @ weights


def fit_degrees_of_freedom(series: pd.Series) -> float:
    """Tail thickness of a Student-t fit, kept where the variance exists."""
    df, _, _ = stats.t.fit(series.to_numpy())
    return float(np.clip(df, 2.5, 100))


def fit_garch(series: pd.Series):
    """GARCH(1,1) with Student-t shocks, fitted to returns in percent."""
    model = arch_model(series * 100, mean="constant", vol="garch", p=1, q=1, dist="t")
    return model.fit(disp="off")


def _garch_returns(series, steps: int, paths: int, rng) -> np.ndarray:
    """Filtered historical simulation: resample the model's own standardized shocks."""
    fit = fit_garch(series)
    p = fit.params
    shocks = np.asarray(fit.std_resid.dropna())
    last_error = float(fit.resid.iloc[-1])
    last_variance = float(fit.conditional_volatility.iloc[-1]) ** 2
    variance = np.full(
        paths, p["omega"] + p["alpha[1]"] * last_error**2 + p["beta[1]"] * last_variance
    )
    out = np.empty((steps, paths))
    for step in range(steps):
        error = np.sqrt(variance) * rng.choice(shocks, paths)
        out[step] = (p["mu"] + error) / 100
        variance = p["omega"] + p["alpha[1]"] * error**2 + p["beta[1]"] * variance
    return out


def simulate_returns(
    returns: pd.DataFrame,
    weights: pd.Series,
    method: str = "student_t",
    steps: int = TRADING_DAYS,
    paths: int = 5000,
    block: int = 21,
    seed: int = 42,
) -> np.ndarray:
    """Simulated daily portfolio returns with shape (steps, paths)."""
    rng = np.random.default_rng(seed)
    history = returns[weights.index].to_numpy()
    w = weights.to_numpy()

    if method in ("normal", "student_t"):
        mean = history.mean(axis=0)
        root = np.linalg.cholesky(np.cov(history, rowvar=False) + 1e-14 * np.eye(len(w)))
        # Projecting onto the weights early avoids storing every asset's draws.
        loading = root.T @ w
        draws = rng.standard_normal((steps, paths, len(w))) @ loading
        if method == "student_t":
            df = fit_degrees_of_freedom(portfolio_series(returns, weights))
            mix = np.sqrt((df - 2) / rng.chisquare(df, (steps, paths)))
            draws = draws * mix
        simulated = mean @ w + draws
    elif method == "bootstrap":
        series = history @ w
        blocks = int(np.ceil(steps / block))
        starts = rng.integers(0, len(series), (paths, blocks))
        index = (starts[:, :, None] + np.arange(block)) % len(series)
        simulated = series[index.reshape(paths, -1)[:, :steps]].T
    elif method == "garch":
        simulated = _garch_returns(portfolio_series(returns, weights), steps, paths, rng)
    else:
        raise ValueError(f"Method must be one of: {', '.join(METHODS)}")
    return np.maximum(simulated, -0.99)


def simulate_values(
    returns: pd.DataFrame, weights: pd.Series, initial_value: float, **settings
) -> np.ndarray:
    """Simulated portfolio values; row 0 is the initial value."""
    if initial_value <= 0:
        raise ValueError("Initial investment must be positive.")
    growth = np.cumprod(1 + simulate_returns(returns, weights, **settings), axis=0)
    return initial_value * np.vstack([np.ones(growth.shape[1]), growth])


def stress_test(returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Portfolio loss during past crises covered by the data."""
    series = portfolio_series(returns, weights)
    rows = {}
    for name, (start, end) in STRESS_PERIODS.items():
        if series.index[0] > pd.Timestamp(start) or series.index[-1] < pd.Timestamp(end):
            continue
        part = series.loc[start:end]
        rows[name] = {
            "Return": float((1 + part).prod() - 1),
            "Max drawdown": float(metrics.drawdown(part).min()),
            "Worst day": float(part.min()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def likely_loss(
    returns: pd.DataFrame,
    weights: pd.Series,
    value: float,
    days: int = 21,
    confidence: float = 0.95,
    paths: int = 5000,
) -> float:
    """Loss exceeded with probability 1 - confidence over a number of trading days.

    Past average growth is removed first. It is too uncertain to be allowed to make a
    risk figure look smaller.
    """
    level = returns - returns.mean()
    moves = simulate_returns(level, weights, "bootstrap", steps=days, paths=paths)
    final = np.prod(1 + moves, axis=0) - 1
    return float(max(-np.quantile(final, 1 - confidence), 0) * value)


def market_shock(betas: pd.Series, values: pd.Series, shock: float) -> pd.Series:
    """Gain or loss per holding if the market moves by the shock and past links hold."""
    return (betas * shock).clip(lower=-1).reindex(values.index) * values
