"""Run the whole check-up on real prices: uv run python scripts/live_check.py

The tests never use the network, so they cannot notice a provider changing its format.
This can. It uses a pretend portfolio and no cache, and fails if prices are missing or old.
"""

import os
import tempfile
from datetime import date
from pathlib import Path

from portopt import checkup, data, decision, portfolio, rebalance, sample
from portopt.currency import money
from portopt.holdings import Lot

OLDEST_DAYS = 7
TARGET = "Risk parity"


def main() -> None:
    data.CACHE_DIR = Path(tempfile.mkdtemp())
    lots = [*sample.paper_lots(data.fetch_prices), Lot("AAPL", 2)]
    held = portfolio.build(lots, "INR")

    age = (date.today() - held.today).days
    if held.stale or age > OLDEST_DAYS:
        raise SystemExit(f"Prices are old: the last one is from {held.today}.")
    if held.benchmark is None:
        raise SystemExit("No benchmark prices.")

    limit, rate, costs = 0.35, 0.06, rebalance.INDIA_COSTS
    target = decision.target_weights(held, TARGET, rate, limit)
    trades = rebalance.plan(held, target, costs=costs, tax=rebalance.INDIA_TAX)
    study = decision.compare(held, rate, limit, costs.buy_bps)
    verdict = decision.judge(held, trades, study, TARGET)

    lines = [
        "## Live check on a pretend portfolio",
        f"{held.source}. {len(held.returns)} days of shared history.",
        f"Value {money(held.total, 'INR')}. {TARGET}: {verdict.headline}",
        *(f"- {reason}" for reason in verdict.reasons),
        "",
        "| Holding | Price (INR) | Weight |",
        "|---|---|---|",
        *(
            f"| {name} | {held.last_prices[name]:,.2f} | {weight:.1%} |"
            for name, weight in held.weights.items()
        ),
        "",
        *(f"- {finding.title}" for finding in checkup.check(held)),
        *(f"- Note: {note}" for note in held.notes),
    ]
    report = "\n".join(lines)
    print(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(summary).write_text(report)


if __name__ == "__main__":
    main()
