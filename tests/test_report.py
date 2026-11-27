from portopt import report
from portopt.strategies import BASELINE, STRATEGIES


def test_study_with_benchmark_formats_as_markdown(returns):
    risk_free = report.rate_series(returns.index, 0.02)
    chosen = {n: STRATEGIES[n] for n in (BASELINE, "Minimum variance")}
    study = report.run_study(returns, risk_free, chosen, samples=100, window=500)
    table = report.add_benchmarks(study, returns, risk_free, {"ZED only": {"ZED": 1.0}})
    text = report.to_markdown(report.format_table(table))
    assert "ZED only" in text
    assert text.count("\n") == 4


def test_rate_series_uses_history(returns, monkeypatch):
    history = returns.iloc[:, 0].iloc[::50] * 0 + 0.05
    monkeypatch.setattr(report.rates, "treasury_bill_rates", lambda: history)
    series = report.rate_series(returns.index)
    assert series.index.equals(returns.index)
    assert series.iloc[-1] == 0.05
