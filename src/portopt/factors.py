"""Fama-French factor exposures, using the free Ken French data library."""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from portopt.data import CACHE_DIR

URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
TRADING_DAYS = 252


def parse_factor_csv(text: str) -> pd.DataFrame:
    """Daily factor returns as decimals. Non-data lines are skipped."""
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if "Mkt-RF" in line), None)
    if header is None:
        raise ValueError("The factor file has no header row.")
    rows = [line for line in lines[header + 1 :] if line.split(",")[0].strip().isdigit()]
    frame = pd.read_csv(io.StringIO("\n".join([lines[header], *rows])), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.to_datetime(frame.index.astype(str), format="%Y%m%d")
    return frame / 100


def download_factors() -> str:
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        return archive.read(archive.namelist()[0]).decode("latin-1")


def load_factors(cache: Path | None = None) -> pd.DataFrame:
    """Factor data, refreshed weekly."""
    cache = cache or CACHE_DIR / "factors.csv"
    if cache.exists() and time.time() - cache.stat().st_mtime < 7 * 86_400:
        return parse_factor_csv(cache.read_text())
    text = download_factors()
    frame = parse_factor_csv(text)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text)
    return frame


def regress(returns: pd.Series, factors: pd.DataFrame, lags: int = 5) -> dict[str, float]:
    """
    Regress daily excess returns on the factors.

    Alpha is annualized. Its t-statistic uses Newey-West standard errors.
    """
    joined = factors.join(returns.rename("portfolio"), how="inner").dropna()
    if len(joined) < 60:
        raise ValueError("Fewer than 60 days overlap with the factor data.")
    y = (joined["portfolio"] - joined["RF"]).to_numpy()
    x = np.column_stack([np.ones(len(joined)), joined[FACTORS].to_numpy()])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta

    scores = x * residual[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    bread = np.linalg.inv(x.T @ x)
    error = np.sqrt(np.diag(bread @ meat @ bread))

    return {
        "Alpha": float(beta[0] * TRADING_DAYS),
        "Alpha t": float(beta[0] / error[0]),
        **{name: float(b) for name, b in zip(FACTORS, beta[1:], strict=True)},
        "R squared": float(1 - residual.var() / y.var()),
    }


def attribution(results: dict, factors: pd.DataFrame) -> pd.DataFrame:
    """Factor exposures of every backtested strategy."""
    rows = {name: regress(result.returns, factors) for name, result in results.items()}
    return pd.DataFrame.from_dict(rows, orient="index")
