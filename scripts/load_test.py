"""Measure the API while several people run the slow test at once.

    uv run python scripts/load_test.py --users 8
    uv run python scripts/load_test.py --users 8 --identical

Starts its own server and sends made-up prices in each request, so it needs no network.
Health checks run alongside, because one slow request should not freeze the others.
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from portopt.sample import DEMO_ASSETS, demo_prices

PORT = 8099
URL = f"http://127.0.0.1:{PORT}"


def request_body(number: int) -> dict:
    """The full test of all seven strategies. A different cost makes a different test."""
    prices = demo_prices()[list(DEMO_ASSETS)]
    return {
        "prices": {
            "dates": [day.date().isoformat() for day in prices.index],
            "assets": {name: prices[name].tolist() for name in prices.columns},
        },
        "cost_bps": 10.0 + number,
    }


def send(body: dict) -> tuple[float, int]:
    start = time.perf_counter()
    reply = requests.post(f"{URL}/backtest", json=body, timeout=600)
    return time.perf_counter() - start, reply.status_code


def wait_until_ready(server: subprocess.Popen, limit: float = 90) -> None:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit("The server stopped before it was ready.")
        try:
            if requests.get(f"{URL}/health", timeout=2).ok:
                return
        except requests.RequestException:
            time.sleep(0.3)
    raise SystemExit("The server did not start in time.")


def measure(users: int, identical: bool) -> dict[str, float]:
    # Warm up with a request no measured one repeats, so start-up is not counted.
    send(request_body(400))
    bodies = [request_body(0 if identical else number) for number in range(users)]
    finished = threading.Event()
    checks: list[float] = []

    def check_health() -> None:
        while not finished.is_set():
            start = time.perf_counter()
            requests.get(f"{URL}/health", timeout=600)
            checks.append(time.perf_counter() - start)
            time.sleep(0.1)

    watcher = threading.Thread(target=check_health)
    watcher.start()
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(users) as pool:
            replies = list(pool.map(send, bodies))
    finally:
        total = time.perf_counter() - start
        finished.set()
        watcher.join()
    times = [seconds for seconds, _ in replies]
    return {
        "users": users,
        "identical": identical,
        "failed": sum(status != 200 for _, status in replies),
        "all_done_s": round(total, 2),
        "median_s": round(float(np.median(times)), 2),
        "slowest_s": round(max(times), 2),
        "health_p95_ms": round(float(np.percentile(checks, 95)) * 1000, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=8)
    parser.add_argument("--identical", action="store_true", help="everyone sends the same request")
    parser.add_argument("--max-seconds", type=float, help="fail if the slowest reply takes longer")
    options = parser.parse_args()

    command = [sys.executable, "-m", "uvicorn", "portopt.api:app", "--port", str(PORT)]
    server = subprocess.Popen([*command, "--log-level", "warning"])
    try:
        wait_until_ready(server)
        result = measure(options.users, options.identical)
    finally:
        server.terminate()
        server.wait(timeout=30)
    print(json.dumps(result))
    if result["failed"]:
        raise SystemExit("Some requests failed.")
    if options.max_seconds and result["slowest_s"] > options.max_seconds:
        raise SystemExit(f"Slower than the {options.max_seconds:.0f} s target.")


if __name__ == "__main__":
    main()
