"""Price loading, validation, caching and fallback between providers."""

import hashlib
import json
import logging
import os
import uuid
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from portopt import sources, telemetry

MIN_OBSERVATIONS = 60
CACHE_SECONDS = 86_400
JUMP = 0.25
MAX_GAP_DAYS = 7
AGREEMENT = 0.001
FILL_DAYS = 5  # how long the last known price may stand in for a missing one
WRONG_FACTOR = 3  # a price this many times too high or low, that soon returns, is an error
CACHE_DIR = Path(os.environ.get("PORTOPT_CACHE", ".cache"))

logger = logging.getLogger(__name__)


def parse_tickers(text: str) -> list[str]:
    """Split comma separated input into unique upper-case tickers, keeping order."""
    tickers = list(dict.fromkeys(t.strip().upper() for t in text.split(",") if t.strip()))
    if len(tickers) < 2:
        raise ValueError("Enter at least two different tickers.")
    return tickers


def wrong_prices(prices: pd.Series) -> pd.Series:
    """The prices that jump to another level and are back within a few days.

    Yahoo sometimes applies a split to a couple of days only: GOLDBEES.NS fell 99% on
    19 December 2019 and recovered two days later. A real crash does not undo itself.
    """
    known = prices[prices > 0].dropna()
    values, i = known.to_numpy(), 1
    wrong: list[int] = []
    while i < len(values):
        before, step = values[i - 1], values[i] / values[i - 1]
        if step > WRONG_FACTOR or step < 1 / WRONG_FACTOR:
            for back in range(i + 1, min(i + 1 + FILL_DAYS, len(values))):
                if abs(values[back] / before - 1) < JUMP:
                    wrong += range(i, back)
                    i = back
                    break
        i += 1
    return known.iloc[wrong]


def _repair(prices: pd.DataFrame) -> pd.DataFrame:
    """Drop wrong prices and use the last known price where a few days are missing."""
    fixed = prices.copy()
    for ticker in prices.columns:
        fixed.loc[wrong_prices(prices[ticker]).index, ticker] = float("nan")
    # Only on days when most holdings traded. Otherwise one asset that trades at weekends
    # would add days on which every share seems to stand still.
    traded = prices.notna().mean(axis=1) > 0.5
    return fixed.ffill(limit=FILL_DAYS)[traded]


def repair_notes(raw: pd.DataFrame, tickers: Sequence[str]) -> list[str]:
    """What clean_prices() changed, for the user to see."""
    raw, notes = raw[list(tickers)].sort_index(), []
    for ticker in tickers:
        wrong = wrong_prices(raw[ticker])
        if len(wrong):
            days = ", ".join(f"{day:%Y-%m-%d}" for day in wrong.index[:3])
            more = f" and {len(wrong) - 3} more" if len(wrong) > 3 else ""
            notes.append(f"Ignored prices for {ticker} that cannot be right: {days}{more}.")
    cleaned = _repair(raw).dropna()
    if len(cleaned):
        last = cleaned.index[-1]
        late = [t for t in tickers if pd.isna(raw.loc[last, t])]
        if late:
            names = ", ".join(late)
            notes.append(f"No price for {names} on {last:%d %b %Y}: the one before is used.")
    return notes


def clean_prices(prices: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """Validate prices and return the common history in the requested ticker order."""
    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise ValueError(f"No price data for: {', '.join(missing)}")

    prices = prices[list(tickers)].sort_index()
    common = _repair(prices).dropna()
    if len(common) < MIN_OBSERVATIONS:
        counts = ", ".join(f"{t}: {prices[t].count()}" for t in tickers)
        raise ValueError(
            f"Only {len(common)} days have prices for every ticker "
            f"(need {MIN_OBSERVATIONS}). Days per ticker: {counts}"
        )
    if (common <= 0).any().any():
        raise ValueError("Prices must be positive.")

    if len(common) < 0.9 * len(prices):
        starts = {t: prices[t].first_valid_index() for t in tickers}
        latest = max(starts, key=lambda t: starts[t])
        warnings.warn(
            f"Sample shortened to {len(common)} of {len(prices)} days; "
            f"{latest} starts on {starts[latest]:%Y-%m-%d}.",
            stacklevel=2,
        )
    return common


@dataclass(frozen=True)
class PriceData:
    """Validated prices and where they came from."""

    prices: pd.DataFrame
    source: str
    fetched_at: datetime
    stale: bool = False
    notes: tuple[str, ...] = ()

    @property
    def last_date(self) -> date:
        return self.prices.index[-1].date()

    @property
    def summary(self) -> str:
        return (
            f"{self.source}, downloaded {self.fetched_at:%d %b %Y %H:%M} UTC, "
            f"latest price {self.last_date:%d %b %Y}"
        )


@dataclass(frozen=True)
class Saved:
    """One cached download and its description."""

    path: Path
    tickers: list[str]
    start: str
    end: str
    source: str
    fetched_at: datetime

    @property
    def complete(self) -> bool:
        """True once the range had ended a full day before the download."""
        return self.fetched_at.date() > date.fromisoformat(self.end)

    @property
    def fresh(self) -> bool:
        age = datetime.now(UTC) - self.fetched_at
        return self.complete or age.total_seconds() < CACHE_SECONDS


def _cache_path(tickers: Sequence[str], start: str, end: str) -> Path:
    key = "|".join([*sorted(tickers), start, end])
    return CACHE_DIR / f"prices_{hashlib.sha256(key.encode()).hexdigest()[:16]}.parquet"


def _save(raw: pd.DataFrame, tickers: Sequence[str], start: str, end: str, source: str) -> None:
    path = _cache_path(tickers, start, end)
    about = {
        "tickers": list(tickers),
        "start": start,
        "end": end,
        "source": source,
        "fetched_at": datetime.now(UTC).isoformat(),
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so another reader never sees half a file.
        partial = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        raw.to_parquet(partial)
        partial.replace(path)
        partial.write_text(json.dumps(about))
        partial.replace(path.with_suffix(".json"))
    except OSError as error:
        logger.warning("Could not save prices: %s", error)


def _describe(path: Path) -> Saved | None:
    try:
        about = json.loads(path.with_suffix(".json").read_text())
        about["fetched_at"] = datetime.fromisoformat(about["fetched_at"])
        return Saved(path=path, **about)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _read(saved: Saved) -> pd.DataFrame | None:
    try:
        return pd.read_parquet(saved.path)
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable cache file %s", saved.path)
        return None


def _last_saved(tickers: Sequence[str], start: str, end: str) -> PriceData | None:
    """Most recent saved prices that cover the tickers from the start date on.

    The end date is part of the cache key and moves every day, so yesterday's download
    has to be found by its description rather than by its file name.
    """
    found = [_describe(path) for path in CACHE_DIR.glob("prices_*.parquet")]
    usable = [s for s in found if s and set(tickers) <= set(s.tickers) and s.start <= start]
    for saved in sorted(usable, key=lambda s: (min(s.end, end), s.fetched_at), reverse=True):
        raw = _read(saved)
        if raw is None:
            continue
        raw = raw[(raw.index >= pd.Timestamp(start)) & (raw.index < pd.Timestamp(end))]
        try:
            prices = clean_prices(raw, tickers)
        except ValueError:
            continue
        stale = saved.end < end or not saved.complete
        notes = tuple(repair_notes(raw, tickers))
        return PriceData(prices, saved.source, saved.fetched_at, stale, notes)
    return None


def quality_notes(prices: pd.DataFrame) -> list[str]:
    """Things in the data a person should check. These are left as they are."""
    notes = []
    moves = calculate_returns(prices)
    for ticker in prices.columns:
        jumps = moves.index[moves[ticker].abs() > JUMP]
        if len(jumps):
            days = ", ".join(f"{day:%Y-%m-%d}" for day in jumps[:3])
            more = f" and {len(jumps) - 3} more" if len(jumps) > 3 else ""
            notes.append(f"{ticker} moved more than {JUMP:.0%} in a day on {days}{more}.")
    gaps = prices.index.to_series().diff().dt.days
    for day, length in gaps[gaps > MAX_GAP_DAYS].head(3).items():
        notes.append(f"No prices for {length:.0f} days before {day:%Y-%m-%d}.")
    return notes


def fetch_prices(tickers: Sequence[str], start: str, end: str, use_cache: bool = True) -> PriceData:
    """Prices from the first place that has them: fresh cache, each provider, old cache.

    One provider supplies every ticker. Mixing them would join series that were adjusted
    for dividends and splits in different ways.
    """
    if use_cache and (saved := _describe(_cache_path(tickers, start, end))) and saved.fresh:
        raw = _read(saved)
        if raw is not None:
            prices = clean_prices(raw, tickers)
            telemetry.price_requests.labels("cache").inc()
            return PriceData(
                prices,
                saved.source,
                saved.fetched_at,
                notes=tuple(repair_notes(raw, tickers) + quality_notes(prices)),
            )

    problems: list[str] = []
    providers_failed = False
    for source in sources.active_sources(tickers):
        try:
            raw = source.get(tickers, start, end)
            prices = clean_prices(raw, tickers)
        except (sources.SourceDown, sources.UnknownTickers, ValueError) as error:
            logger.warning("%s: %s", source.label, error)
            problems.append(f"{source.label}: {error}")
            if isinstance(error, sources.SourceDown):
                providers_failed = True
                telemetry.provider_failures.labels(source.label).inc()
            continue
        if use_cache:
            _save(raw, tickers, start, end, source.label)
        telemetry.price_requests.labels(source.label).inc()
        notes = repair_notes(raw, tickers) + quality_notes(prices)
        if problems:
            notes.insert(0, f"Used {source.label} because {'; '.join(problems)}.")
        return PriceData(prices, source.label, datetime.now(UTC), notes=tuple(notes))

    reason = "; ".join(problems) or "no price source is switched on for these tickers"
    # A misspelled ticker or too short a range is the user's to fix, not an outage.
    if use_cache and (providers_failed or not problems):
        last = _last_saved(tickers, start, end)
        if last:
            telemetry.price_requests.labels("old").inc()
            notes = [*last.notes, *quality_notes(last.prices)]
            if last.stale:
                notes.insert(
                    0,
                    f"Live prices are unavailable ({reason}). Showing saved prices that "
                    f"stop on {last.last_date:%d %b %Y}.",
                )
            return replace(last, notes=tuple(notes))
    telemetry.price_requests.labels("none").inc()
    raise ValueError(f"No price data available. {reason}.")


def get_prices(
    tickers: Sequence[str], start: str, end: str, use_cache: bool = True
) -> pd.DataFrame:
    """Validated prices only. Anything worth knowing about them is raised as a warning."""
    found = fetch_prices(tickers, start, end, use_cache)
    for note in found.notes:
        warnings.warn(note, stacklevel=2)
    return found.prices


def compare_sources(tickers: Sequence[str], start: str, end: str) -> pd.DataFrame:
    """How often two providers report the same daily return, within 0.1 percentage points.

    Returns are compared rather than prices, because providers may adjust past prices for
    dividends from different starting points.
    """
    available = sources.active_sources(tickers)
    if len(available) < 2:
        raise ValueError("Comparing needs two price sources. Set TIINGO_API_KEY to add Tiingo.")
    first, second = available[:2]
    try:
        left = calculate_returns(clean_prices(first.get(tickers, start, end), tickers))
        right = calculate_returns(clean_prices(second.get(tickers, start, end), tickers))
    except (sources.SourceDown, sources.UnknownTickers) as error:
        raise ValueError(f"Could not compare sources: {error}") from error
    days = left.index.intersection(right.index)
    if days.empty:
        raise ValueError("The two sources share no trading days.")
    difference = (left.loc[days] - right.loc[days]).abs()
    return pd.DataFrame(
        {
            "days": len(days),
            "agree": (difference <= AGREEMENT).mean(),
            "largest_difference": difference.max(),
            "worst_day": difference.idxmax().dt.strftime("%Y-%m-%d"),
        }
    ).rename_axis("ticker")


def load_csv(path: str | Path, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Load prices from a CSV file with a date column followed by one column per ticker."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.columns = pd.Index([str(c).strip().upper() for c in prices.columns])
    return clean_prices(prices, list(tickers or prices.columns))


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily simple returns."""
    return prices.pct_change(fill_method=None).dropna()
