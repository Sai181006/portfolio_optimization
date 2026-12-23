"""Load holdings from Zerodha. It can only read them: there is no order code here.

Zerodha's login gives a token that could also place orders. So the token is used for one
request, cancelled straight away, and never logged, saved or shown.
"""

import hashlib
import logging
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import quote, urlencode

import requests

from portopt.holdings import Lot

LOGIN_URL = "https://kite.zerodha.com/connect/login"
API_URL = "https://api.kite.trade"
SUFFIXES = {"NSE": ".NS", "BSE": ".BO"}
RESTRICTED = ("-BE", "-BZ")  # the same share, traded under stricter rules
BONDS = ("-GB", "-GS")
LOGIN_SECONDS = 600

logger = logging.getLogger(__name__)


class BrokerError(Exception):
    """The holdings could not be loaded. The message is safe to show."""


@dataclass(frozen=True)
class Keys:
    key: str
    secret: str = field(repr=False)


def keys() -> Keys | None:
    """KITE_API_KEY and KITE_API_SECRET, or None when the connection is not set up."""
    key, secret = os.environ.get("KITE_API_KEY", ""), os.environ.get("KITE_API_SECRET", "")
    return Keys(key, secret) if key and secret else None


class Logins:
    """Logins this app started. A reply that matches none of them is refused.

    Otherwise a link made by someone else could load their account into this app.
    """

    def __init__(self) -> None:
        self._started: dict[str, float] = {}
        self._lock = threading.Lock()

    def start(self, key: str) -> str:
        """The address to send the user to."""
        state, now = secrets.token_urlsafe(24), time.monotonic()
        with self._lock:
            self._started = {s: t for s, t in self._started.items() if now - t < LOGIN_SECONDS}
            self._started[state] = now
        returned = urlencode({"state": state})
        return f"{LOGIN_URL}?v=3&api_key={quote(key)}&redirect_params={quote(returned)}"

    def finish(self, state: str) -> None:
        """Accept a reply once."""
        with self._lock:
            started = self._started.pop(state, None)
        if started is None or time.monotonic() - started > LOGIN_SECONDS:
            raise BrokerError("This login was not started here, or it is too old. Try again.")


logins = Logins()


def _call(method: str, path: str, **options) -> object:
    headers = {"X-Kite-Version": "3", **options.pop("headers", {})}
    try:
        reply = requests.request(method, API_URL + path, headers=headers, timeout=15, **options)
        body = reply.json()
    except (requests.RequestException, ValueError) as error:
        # Only the type: the full message can contain the address, and that the token.
        logger.warning("Zerodha %s failed: %s", path, type(error).__name__)
        raise BrokerError("Zerodha could not be reached. Try again, or upload a CSV.") from None
    if not reply.ok or not isinstance(body, dict) or "data" not in body:
        logger.warning("Zerodha %s answered %s", path, reply.status_code)
        if reply.status_code in (400, 403):
            raise BrokerError(
                "Zerodha refused the login. Check the API key and secret."
            )
        if reply.status_code == 429:
            raise BrokerError("Zerodha is receiving too many requests. Wait a minute and retry.")
        raise BrokerError(f"Zerodha answered with an error ({reply.status_code}). Try again later.")
    return body["data"]


def load(found: Keys, request_token: str) -> tuple[list[Lot], list[str]]:
    """Holdings and notes about anything left out."""
    checksum = hashlib.sha256((found.key + request_token + found.secret).encode()).hexdigest()
    session = _call(
        "POST",
        "/session/token",
        data={"api_key": found.key, "request_token": request_token, "checksum": checksum},
    )
    token = session.get("access_token") if isinstance(session, dict) else None
    if not token:
        raise BrokerError("Zerodha did not complete the login. Try again.")
    try:
        headers = {"Authorization": f"token {found.key}:{token}"}
        rows = _call("GET", "/portfolio/holdings", headers=headers)
    finally:
        try:
            _call("DELETE", "/session/token", params={"api_key": found.key, "access_token": token})
        except BrokerError:
            logger.warning("The Zerodha session could not be closed; it ends at 6 AM.")
    return to_lots(rows)


def to_lots(rows: object) -> tuple[list[Lot], list[str]]:
    if not isinstance(rows, list):
        raise BrokerError("Zerodha sent holdings in a form this app does not know.")
    lots, skipped, borrowed = [], [], []
    try:
        for row in rows:
            name, suffix = str(row["tradingsymbol"]).upper(), SUFFIXES.get(row["exchange"])
            if (row.get("mtf") or {}).get("quantity"):
                borrowed.append(name)
            # Shares bought yesterday are owned but not yet delivered.
            quantity = float(row["quantity"]) + float(row.get("t1_quantity") or 0)
            if quantity <= 0:
                continue
            if suffix is None or name.endswith(BONDS):
                skipped.append(name)
                continue
            for ending in RESTRICTED:
                name = name.removesuffix(ending)
            # Shares moved in from another broker have a cost of 0, which means unknown.
            lots.append(Lot(name + suffix, quantity, float(row.get("average_price") or 0) or None))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise BrokerError("Zerodha sent holdings in a form this app does not know.") from None
    if not lots:
        raise BrokerError("This Zerodha account holds no shares that the app can check.")
    notes = []
    if skipped:
        notes.append(f"Left out, because no price source covers them: {', '.join(skipped)}.")
    if borrowed:
        notes.append(f"Shares bought with borrowed money are not counted: {', '.join(borrowed)}.")
    notes.append(
        "Zerodha does not send purchase dates, so tax is worked out at the higher short-term "
        "rate and yearly return is blank. Add dates under Type them in."
    )
    return lots, notes
