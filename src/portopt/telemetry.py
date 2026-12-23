"""Counts, timings and structured logs. Never amounts, and no tickers in the metrics.

GET /metrics serves the numbers in the Prometheus text format.
"""

import json
import logging
import re
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

# Our own registry, so reloading the module in development does not register names twice.
registry = CollectorRegistry()
SECONDS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 80)

request_seconds = Histogram(
    "portopt_request_seconds",
    "Time to answer a request",
    ["method", "route", "status"],
    registry=registry,
    buckets=SECONDS,
)
study_requests = Counter(
    "portopt_study_requests",
    "Requests for the slow test: started, shared with an earlier one, or refused",
    ["outcome"],
    registry=registry,
)
study_seconds = Histogram(
    "portopt_study_seconds",
    "Time from asking for a test to its result, including the wait for a free worker",
    registry=registry,
    buckets=SECONDS,
)
studies_unfinished = Gauge(
    "portopt_studies_unfinished", "Tests running or waiting", registry=registry
)
price_requests = Counter(
    "portopt_price_requests",
    "Where prices came from: cache, a provider, old saved prices, or nowhere",
    ["origin"],
    registry=registry,
)
provider_failures = Counter(
    "portopt_provider_failures",
    "Providers that could not be reached or sent bad data",
    ["provider"],
    registry=registry,
)

request_id: ContextVar[str] = ContextVar("request_id", default="-")


def accept_id(sent: str | None) -> str:
    """The caller's request ID if it is safe to put in a log, otherwise a new one."""
    return sent if sent and re.fullmatch(r"[\w-]{1,64}", sent, re.ASCII) else uuid.uuid4().hex


class JsonLines(logging.Formatter):
    """One JSON object per line, so logs can be searched by field."""

    def format(self, record: logging.LogRecord) -> str:
        line = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "request_id": request_id.get(),
            "message": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line)


def log_to_stderr() -> None:
    """Used by the API. The app and command line keep Python's normal logging."""
    logger = logging.getLogger("portopt")
    if not any(isinstance(h.formatter, JsonLines) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLines())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
