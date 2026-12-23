from dataclasses import replace
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from portopt import sample
from portopt.api import app
from portopt.data import PriceData

client = TestClient(app)


@pytest.fixture
def body(prices):
    return {
        "prices": {
            "dates": [d.date().isoformat() for d in prices.index],
            "assets": {name: prices[name].tolist() for name in prices.columns},
        },
        "risk_free_rate": 0.02,
    }


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_optimize(body):
    reply = client.post("/optimize", json={**body, "max_weight": 0.4}).json()
    assert sum(reply["weights"].values()) == pytest.approx(1)
    assert max(reply["weights"].values()) <= 0.4 + 1e-9
    assert "Not investment advice" in reply["note"]


def test_backtest(body):
    request = {**body, "strategies": ["Minimum variance"], "window": 500}
    reply = client.post("/backtest", json=request)
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert set(result["verdict"]) == {"Equal weight", "Minimum variance"}
    assert result["verdict"]["Equal weight"]["p"] is None
    assert "equal weight" in result["conclusion"]


def test_downloads_by_ticker(prices, monkeypatch):
    found = PriceData(prices[["ABC", "ZED"]], "Test source", datetime(2024, 1, 1), stale=True)
    monkeypatch.setattr("portopt.data.fetch_prices", lambda names, start, end: found)
    reply = client.post("/optimize", json={"tickers": ["abc", "zed"]})
    assert set(reply.json()["weights"]) == {"ABC", "ZED"}
    assert reply.json()["data"]["source"] == "Test source"
    assert reply.json()["data"]["stale"] is True


@pytest.mark.parametrize(
    "path,change,message",
    [
        ("/optimize", {"views": {"ABC": 0.1}}, "black_litterman"),
        ("/backtest", {"strategies": ["magic"]}, "Unknown"),
        ("/backtest", {"strategies": ["Equal weight"]}, "at least one"),
        ("/backtest", {"window": 2000}, "needs more"),
    ],
)
def test_clear_errors(body, path, change, message):
    reply = client.post(path, json={**body, **change})
    assert reply.status_code == 422
    assert message in reply.json()["detail"]


def test_rejects_uneven_prices(body):
    body["prices"]["assets"]["ABC"] = body["prices"]["assets"]["ABC"][:-1]
    assert "one price per date" in client.post("/optimize", json=body).json()["detail"]


def test_rejects_limits_outside_range(body):
    assert client.post("/optimize", json={**body, "max_weight": 2}).status_code == 422
    assert client.post("/optimize", json={}).status_code == 422


@pytest.fixture
def demo_market(monkeypatch):
    """Answer with the made-up demo prices, under Indian ticker names."""

    def fetch(tickers, start, end):
        bare = [name.removesuffix(".NS") for name in tickers]
        found = sample.demo_fetch(bare, start, end)
        return replace(found, prices=found.prices.set_axis(list(tickers), axis=1))

    monkeypatch.setattr("portopt.data.fetch_prices", fetch)
    return {
        "holdings": [
            {
                "ticker": "softco.ns",
                "quantity": 500,
                "average_cost": 300,
                "bought_on": "2025-01-02",
            },
            {"ticker": "GOLDFUND.NS", "quantity": 100},
            {"ticker": "GRIDCO.NS", "quantity": 100},
        ],
        "benchmark": "INDEX.NS",
    }


def test_checkup(demo_market):
    reply = client.post("/checkup", json=demo_market)
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert result["findings"][0]["title"].endswith("SOFTCO.NS")
    assert result["holdings"]["GRIDCO.NS"]["Gain"] is None
    assert sum(row["Risk share"] for row in result["holdings"].values()) == pytest.approx(1)


def test_rebalance(demo_market):
    request = {**demo_market, "target": "Equal weight", "new_money": 10_000}
    reply = client.post("/rebalance", json=request)
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert {"Ticker", "Action", "Shares"} <= set(result["trades"][0])
    assert isinstance(result["worth_it"], bool)
    assert client.post("/rebalance", json={**demo_market, "target": "luck"}).status_code == 422


def test_portfolio_requests_are_validated():
    assert client.post("/checkup", json={"holdings": []}).status_code == 422
    bad = {"holdings": [{"ticker": "BRK.B", "quantity": 1}]}
    assert "BRK-B" in client.post("/checkup", json=bad).json()["detail"]
