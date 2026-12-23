from datetime import date

import pandas as pd
import pytest

from portopt import holdings
from portopt.holdings import Lot

KITE = b"""Instrument,Qty.,Avg. cost,LTP,Cur. val,P&L
INFY,10,"1,450.50",1500,15000,495
RELIANCE,4,2400,2500,10000,400
"""
CONSOLE = b"""\xef\xbb\xbfClient ID,AB1234
Equity Holdings Statement as on 2026-12-22

Symbol,ISIN,Sector,Quantity Available,Average Price,Previous Closing Price
TCS,INE467B01029,IT,3,3200.5,3300
Total,,,3,,
"""


def test_reads_common_broker_files():
    assert holdings.read_csv(KITE, ".NS") == [
        Lot("INFY.NS", 10, 1450.5),
        Lot("RELIANCE.NS", 4, 2400),
    ]
    assert holdings.read_csv(CONSOLE, ".NS") == [Lot("TCS.NS", 3, 3200.5)]


def test_download_can_be_uploaded_again():
    lots = [Lot("INFY.NS", 10, 1450.5, date(2025, 3, 1)), Lot("AAPL", 2.5)]
    saved = holdings.to_table(lots).to_csv(index=False).encode()
    assert holdings.read_csv(saved, ".NS")[0] == lots[0]
    assert holdings.read_csv(saved) == lots


@pytest.mark.parametrize(
    "row,message",
    [
        ({"Ticker": "A", "Quantity": "ten"}, "not a number"),
        ({"Ticker": "A", "Quantity": -5}, "short positions"),
        ({"Ticker": "A", "Quantity": "inf"}, "not a number"),
        ({"Ticker": "A", "Quantity": 5, "Average cost": -1}, "negative"),
        ({"Ticker": "A", "Quantity": 5, "Bought on": "2030-01-01"}, "future"),
        ({"Ticker": "A", "Quantity": 5, "Bought on": "soon"}, "not a date"),
        ({"Ticker": "", "Quantity": 5}, "at least one"),
        ({"Name": "A", "Quantity": 5}, "Ticker"),
    ],
)
def test_bad_rows_are_explained(row, message):
    with pytest.raises(ValueError, match=message):
        holdings.parse_lots(pd.DataFrame([row]), today=date(2026, 12, 23))


def test_indian_dates_put_the_day_first():
    table = pd.DataFrame([{"Ticker": "A", "Quantity": 1, "Buy date": "05/03/2025"}])
    assert holdings.parse_lots(table)[0].bought == date(2025, 3, 5)


def test_not_a_csv():
    with pytest.raises(ValueError, match="CSV"):
        holdings.read_csv(b"PK\x03\x04\xff\xfe\x00")
    with pytest.raises(ValueError, match="No header"):
        holdings.read_csv(b"a,b\n1,2\n")


def test_long_term_starts_after_twelve_months():
    lot = Lot("A", 1, 10, date(2025, 3, 1))
    assert not lot.long_term(date(2026, 3, 1))
    assert lot.long_term(date(2026, 3, 2))
    assert not Lot("A", 1, 10).long_term(date(2026, 3, 2))


def test_money_weighted_return():
    year = [(date(2024, 1, 1), -100.0), (date(2024, 12, 31), 110.0)]
    assert holdings.money_weighted_return(year) == pytest.approx(0.10, abs=1e-6)
    # The second deposit had half the time to grow.
    two = [(date(2025, 1, 1), -100.0), (date(2025, 7, 2), -100.0), (date(2026, 1, 1), 215.0)]
    rate = holdings.money_weighted_return(two)
    assert 100 * (1 + rate) + 100 * (1 + rate) ** (183 / 365) == pytest.approx(215, abs=1e-6)
    assert (
        holdings.money_weighted_return([(date(2026, 1, 1), -100), (date(2026, 1, 5), 101)]) is None
    )
    assert holdings.money_weighted_return([]) is None
