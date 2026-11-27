import numpy as np
import pandas as pd
import pytest

from portopt import factors

TEXT = """This file was created by someone.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20200102,    0.86,   -0.97,   -0.33,    0.21,   -0.22,    0.006
20200103,   -0.67,    0.30,    0.00,   -0.13,   -0.11,    0.006

Copyright notice
"""


def test_parse_reads_data_rows_only():
    frame = factors.parse_factor_csv(TEXT)
    assert len(frame) == 2
    assert frame.loc["2020-01-02", "Mkt-RF"] == pytest.approx(0.0086)


def test_parse_rejects_other_files():
    with pytest.raises(ValueError):
        factors.parse_factor_csv("hello")


def test_regression_recovers_known_exposures():
    rng = np.random.default_rng(1)
    index = pd.bdate_range("2018-01-01", periods=1500)
    table = pd.DataFrame(rng.normal(0, 0.008, (1500, 5)), index=index, columns=factors.FACTORS)
    table["RF"] = 0.0001
    noise = rng.normal(0, 0.001, 1500)
    returns = 0.0001 + 0.0002 + 0.9 * table["Mkt-RF"] - 0.4 * table["HML"] + noise
    result = factors.regress(returns, table)
    assert result["Mkt-RF"] == pytest.approx(0.9, abs=0.02)
    assert result["HML"] == pytest.approx(-0.4, abs=0.02)
    assert result["Alpha"] == pytest.approx(0.0002 * 252, abs=0.015)
    assert result["Alpha t"] > 4
    assert result["R squared"] > 0.9


def test_regression_needs_overlap():
    empty = pd.DataFrame(columns=[*factors.FACTORS, "RF"], index=pd.DatetimeIndex([]))
    with pytest.raises(ValueError):
        factors.regress(pd.Series([0.1], index=pd.bdate_range("2020-01-01", periods=1)), empty)


def test_factors_are_cached(tmp_path, monkeypatch):
    calls = []

    def fake():
        calls.append(1)
        return TEXT

    monkeypatch.setattr(factors, "download_factors", fake)
    cache = tmp_path / "f.csv"
    factors.load_factors(cache)
    factors.load_factors(cache)
    assert len(calls) == 1
