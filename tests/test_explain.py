import pandas as pd
import pytest
import requests

from portopt import explain
from portopt.strategies import BASELINE

METRICS = pd.DataFrame(
    {"Sharpe": [0.8, 0.6], "CAGR": [0.1, 0.08], "Max drawdown": [-0.3, -0.25]},
    index=["Risk parity", BASELINE],
)
VERDICT = pd.DataFrame(
    {"Turnover": [0.3, 0.15], "Verdict": ["Not proven", "Baseline"]}, index=METRICS.index
)


class Reply:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.text}}]}


def configure(monkeypatch, reply):
    monkeypatch.setenv("PORTOPT_LLM_URL", "http://localhost/v1/chat/completions")
    monkeypatch.setenv("PORTOPT_LLM_MODEL", "test-model")

    def post(*args, **kwargs):
        if isinstance(reply, Exception):
            raise reply
        return Reply(reply)

    monkeypatch.setattr(explain.requests, "post", post)


def summarize():
    return explain.summarize(METRICS, VERDICT, "Nothing was proven.")


def test_rules_are_the_default(monkeypatch):
    monkeypatch.delenv("PORTOPT_LLM_URL", raising=False)
    text, source = summarize()
    assert source == "rules"
    assert "Risk parity" in text
    assert explain.is_grounded(text, explain.facts(METRICS, VERDICT, "Nothing was proven."))


def test_grounded_reply_is_used(monkeypatch):
    configure(monkeypatch, "Risk parity scored 0.80 and equal weight 0.60.")
    text, source = summarize()
    assert text.startswith("Risk parity scored")
    assert "AI generated" in source


@pytest.mark.parametrize(
    "reply",
    [
        "Risk parity returned 42.0% a year.",
        "You should buy risk parity.",
        requests.ConnectionError("offline"),
    ],
)
def test_bad_replies_fall_back_to_rules(monkeypatch, reply):
    configure(monkeypatch, reply)
    assert summarize()[1] == "rules"
