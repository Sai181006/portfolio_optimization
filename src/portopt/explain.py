"""Plain-English summaries of backtest results.

The default summary is written by fixed rules. A language model can optionally
rephrase it through any OpenAI-compatible chat endpoint. Its answer is rejected if
it contains numbers that were not supplied or reads like a recommendation.
"""

import json
import logging
import os
import re

import pandas as pd
import requests

from portopt.strategies import BASELINE

logger = logging.getLogger(__name__)

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
ADVICE = re.compile(
    r"\b(you should|we recommend|i recommend|recommended|buy|sell|invest in|guaranteed?)\b",
    re.IGNORECASE,
)
INSTRUCTIONS = (
    "Rewrite the summary of a historical portfolio backtest in at most 150 words of plain "
    "English. Use only the numbers provided, written exactly as given. Do not give advice, "
    "recommendations or predictions."
)


def facts(metrics: pd.DataFrame, verdict: pd.DataFrame, conclusion: str) -> dict:
    """The rounded figures a summary is allowed to use."""
    strategies = {}
    for name, row in metrics.iterrows():
        if name not in verdict.index:
            continue
        strategies[str(name)] = {
            "sharpe": f"{row['Sharpe']:.2f}",
            "yearly growth": f"{row['CAGR']:.1%}",
            "worst fall": f"{row['Max drawdown']:.1%}",
            "yearly turnover": f"{verdict.loc[name, 'Turnover']:.0%}",
            "verdict": verdict.loc[name, "Verdict"],
        }
    return {"conclusion": conclusion, "strategies": strategies}


def rule_based_summary(summary_facts: dict) -> str:
    strategies = summary_facts["strategies"]
    best = max(strategies, key=lambda n: float(strategies[n]["sharpe"]))
    top = strategies[best]
    lines = [
        summary_facts["conclusion"],
        f"{best} had the highest Sharpe ratio ({top['sharpe']}), growing {top['yearly growth']} "
        f"a year with a worst fall of {top['worst fall']}.",
    ]
    if best != BASELINE and BASELINE in strategies:
        base = strategies[BASELINE]
        lines.append(
            f"{BASELINE} scored {base['sharpe']} with yearly turnover of "
            f"{base['yearly turnover']}, against {top['yearly turnover']} for {best}."
        )
    lines.append("These are historical results and not investment advice.")
    return " ".join(lines)


def is_grounded(text: str, summary_facts: dict) -> bool:
    """True when every number appears in the facts and no advice is given."""
    allowed = set(NUMBER.findall(json.dumps(summary_facts)))
    body = re.sub(r"not investment advice", "", text, flags=re.IGNORECASE)
    return set(NUMBER.findall(text)) <= allowed and not ADVICE.search(body)


def llm_settings() -> dict | None:
    url = os.environ.get("PORTOPT_LLM_URL")
    model = os.environ.get("PORTOPT_LLM_MODEL")
    if not url or not model:
        return None
    return {"url": url, "model": model, "key": os.environ.get("PORTOPT_LLM_KEY")}


def request_rewrite(settings: dict, summary_facts: dict, draft: str) -> str:
    headers = {"Authorization": f"Bearer {settings['key']}"} if settings["key"] else {}
    content = f"Facts: {json.dumps(summary_facts)}\nSummary: {draft}"
    response = requests.post(
        settings["url"],
        headers=headers,
        json={
            "model": settings["model"],
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": content},
            ],
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def summarize(metrics: pd.DataFrame, verdict: pd.DataFrame, conclusion: str) -> tuple[str, str]:
    """Return the summary text and how it was produced."""
    summary_facts = facts(metrics, verdict, conclusion)
    draft = rule_based_summary(summary_facts)
    settings = llm_settings()
    if settings is None:
        return draft, "rules"
    try:
        text = request_rewrite(settings, summary_facts, draft)
    except (requests.RequestException, KeyError, IndexError, ValueError, AttributeError) as error:
        logger.warning("Language model request failed: %s", error)
        return draft, "rules"
    if not text or not is_grounded(text, summary_facts):
        logger.warning("Language model answer failed the fact check.")
        return draft, "rules"
    return text, "language model (AI generated, numbers checked)"
