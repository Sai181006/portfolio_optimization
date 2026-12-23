"""What the user owns: purchases ("lots"), read from a table or a broker's CSV file."""

import csv
import io
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import brentq

MAX_HOLDINGS = 50
FIELDS = ("Ticker", "Quantity", "Average cost", "Bought on")

# Column names used by common brokers, compared without spaces, case or punctuation.
ALIASES = {
    "Ticker": ("ticker", "symbol", "instrument", "tradingsymbol", "stocksymbol", "scrip"),
    "Quantity": ("quantity", "qty", "shares", "units", "quantityavailable", "totalquantity"),
    "Average cost": (
        *("averagecost", "avgcost", "averageprice", "avgprice", "averagebuyprice"),
        *("avgbuyprice", "buyaverage", "buyprice", "purchaseprice", "costpershare"),
    ),
    "Bought on": ("boughton", "buydate", "purchasedate", "dateacquired", "tradedate"),
}


@dataclass(frozen=True)
class Lot:
    """One purchase. Cost is per share, in the currency the share trades in."""

    ticker: str
    quantity: float
    cost: float | None = None
    bought: date | None = None

    def long_term(self, today: date) -> bool:
        """Held for more than twelve months. An unknown date counts as short term."""
        return self.bought is not None and today > self.anniversary

    @property
    def anniversary(self) -> date:
        if self.bought is None:
            raise ValueError(f"{self.ticker} has no purchase date.")
        return (pd.Timestamp(self.bought) + pd.DateOffset(years=1)).date()


def _number(value: object, what: str) -> float | None:
    text = re.sub(r"[,\s₹$€£]", "", str(value))
    if text.lower() in ("", "nan", "none", "nat", "-", "n/a", "<na>"):
        return None
    try:
        number = float(text)
    except ValueError:
        number = np.nan
    if not np.isfinite(number):
        raise ValueError(f"{what} is not a number: '{value}'.")
    return number


def _date(value: object, what: str) -> date | None:
    if value is None or value is pd.NaT or str(value).strip().lower() in ("", "nan", "none", "nat"):
        return None
    text = str(value).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return pd.to_datetime(text, dayfirst=True).date()
    except (ValueError, TypeError) as error:
        raise ValueError(f"{what} is not a date: '{value}'. Use 2025-03-31.") from error


def _rename(columns: Iterable[object]) -> dict[object, str]:
    """Map a broker's column names to ours. The first match for each field wins."""
    names, taken = {}, set()
    for column in columns:
        plain = re.sub(r"[^a-z]", "", str(column).lower())
        for field, aliases in ALIASES.items():
            if plain in aliases and field not in taken:
                names[column] = field
                taken.add(field)
    return names


def parse_lots(table: pd.DataFrame, suffix: str = "", today: date | None = None) -> list[Lot]:
    """Read lots from a table. The suffix (.NS) is added to tickers that have none."""
    today = today or date.today()
    table = table.rename(columns=_rename(table.columns))
    absent = [field for field in FIELDS[:2] if field not in table.columns]
    if absent:
        raise ValueError(f"The table needs a column for: {' and '.join(absent)}.")

    lots = []
    for position, row in enumerate(table.to_dict("records"), start=1):
        ticker = str(row["Ticker"] or "").strip().upper()
        if ticker in ("", "NAN", "NONE", "<NA>", "TOTAL"):
            continue
        where = f"Row {position} ({ticker})"
        quantity = _number(row["Quantity"], f"{where}: quantity")
        if not quantity:
            continue
        cost = _number(row.get("Average cost"), f"{where}: average cost")
        bought = _date(row.get("Bought on"), f"{where}: purchase date")
        if quantity < 0:
            raise ValueError(f"{where}: short positions are not supported.")
        if cost is not None and cost < 0:
            raise ValueError(f"{where}: average cost cannot be negative.")
        if bought and bought > today:
            raise ValueError(f"{where}: the purchase date is in the future.")
        if suffix and "." not in ticker and not ticker.startswith("^"):
            ticker += suffix
        lots.append(Lot(ticker, quantity, cost, bought))
    if not lots:
        raise ValueError("Add at least one holding with a ticker and a quantity.")
    if len({lot.ticker for lot in lots}) > MAX_HOLDINGS:
        raise ValueError(f"At most {MAX_HOLDINGS} different holdings are supported.")
    return lots


def read_csv(content: bytes, suffix: str = "") -> list[Lot]:
    """Read a CSV file. Broker reports often have title rows above the real header."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("This is not a CSV file. Save the spreadsheet as CSV first.") from error
    rows = list(csv.reader(io.StringIO(text)))
    for position, row in enumerate(rows):
        if {"Ticker", "Quantity"} <= set(_rename(row).values()):
            width = len(row)
            body = [(line + [""] * width)[:width] for line in rows[position + 1 :]]
            return parse_lots(pd.DataFrame(body, columns=row), suffix)
    raise ValueError("No header found. The file needs a ticker (or symbol) and a quantity column.")


def to_table(lots: Sequence[Lot]) -> pd.DataFrame:
    return pd.DataFrame(
        [(lot.ticker, lot.quantity, lot.cost, lot.bought) for lot in lots], columns=list(FIELDS)
    )


def quantities(lots: Sequence[Lot]) -> pd.Series:
    """Total shares per ticker, in the order first seen."""
    totals: dict[str, float] = {}
    for lot in lots:
        totals[lot.ticker] = totals.get(lot.ticker, 0.0) + lot.quantity
    return pd.Series(totals, dtype=float)


def money_weighted_return(flows: Sequence[tuple[date, float]]) -> float | None:
    """Yearly return (XIRR) of dated cash flows: money in is negative, money out positive."""
    if not flows or not any(v < 0 for _, v in flows) or not any(v > 0 for _, v in flows):
        return None
    first = min(day for day, _ in flows)
    years = np.array([(day - first).days / 365 for day, _ in flows])
    amounts = np.array([value for _, value in flows])
    if years.max() < 30 / 365:  # a yearly rate from a few days is meaningless
        return None

    def present_value(rate: float) -> float:
        return float(np.sum(amounts / (1 + rate) ** years))

    try:
        return float(brentq(present_value, -0.9999, 1000))
    except ValueError:
        return None
