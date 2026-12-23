"""Zerodha is played by a small local server that checks what the real one checks."""

import hashlib
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from portopt import broker
from portopt.broker import BrokerError, Keys, Logins
from portopt.holdings import Lot

KEYS = Keys("my-key", "my-secret")


def row(name, exchange="NSE", quantity=10, **more):
    return {
        "tradingsymbol": name,
        "exchange": exchange,
        "quantity": quantity,
        "t1_quantity": 0,
        "average_price": 100.5,
        "mtf": {"quantity": 0},
        **more,
    }


@pytest.fixture
def kite(monkeypatch):
    class Server(BaseHTTPRequestHandler):
        rows, status, open_sessions, calls = [row("INFY")], 200, set(), []

        def reply(self, status, data):
            self.send_response(status)
            self.end_headers()
            body = {"data": data} if status == 200 else {"message": "secret detail"}
            self.wfile.write(json.dumps(body).encode())

        def do_POST(self):
            sent = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
            expected = hashlib.sha256(b"my-key" + b"one-time" + b"my-secret").hexdigest()
            Server.calls.append("login")
            if sent["checksum"] != [expected] or self.headers["X-Kite-Version"] != "3":
                return self.reply(403, None)
            Server.open_sessions.add("tok")
            self.reply(200, {"access_token": "tok"})

        def do_GET(self):
            Server.calls.append(self.path)
            allowed = self.headers["Authorization"] == "token my-key:tok"
            self.reply(Server.status if allowed else 403, Server.rows)

        def do_DELETE(self):
            Server.calls.append("logout")
            token = parse_qs(urlsplit(self.path).query)["access_token"][0]
            Server.open_sessions.discard(token)
            self.reply(200, True)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(broker, "API_URL", f"http://127.0.0.1:{server.server_port}")
    yield Server
    server.shutdown()
    server.server_close()


def test_reads_holdings_then_logs_out(kite):
    lots, notes = broker.load(KEYS, "one-time")
    assert lots == [Lot("INFY.NS", 10, 100.5)]
    assert "purchase dates" in notes[-1]
    assert kite.calls == ["login", "/portfolio/holdings", "logout"]
    assert not kite.open_sessions


def test_logs_out_even_when_reading_fails(kite):
    kite.status = 500
    with pytest.raises(BrokerError, match="500"):
        broker.load(KEYS, "one-time")
    assert not kite.open_sessions


def test_refused_login_is_explained_without_leaking(kite, caplog):
    with caplog.at_level(logging.DEBUG, "portopt"), pytest.raises(BrokerError) as caught:
        broker.load(KEYS, "wrong-token")
    shown = str(caught.value) + caplog.text + repr(KEYS)
    assert "refused" in shown
    assert not any(word in shown for word in ("wrong-token", "my-secret", "secret detail"))


def test_unreachable_does_not_leak_the_token(monkeypatch, caplog):
    monkeypatch.setattr(broker, "API_URL", "http://127.0.0.1:9")
    with pytest.raises(BrokerError, match="could not be reached"):
        broker._call("DELETE", "/session/token", params={"access_token": "private"})
    assert "private" not in caplog.text


def test_holdings_become_lots():
    lots, notes = broker.to_lots(
        [
            row("M&M", quantity=5, t1_quantity=2),
            row("SBIN", "BSE"),
            row("SUZLON-BE", average_price=0),
            row("BAJAJ-AUTO"),
            row("SGBMAR29-GB"),
            row("GONE", quantity=0),
            row("LOAN", mtf={"quantity": 3}),
        ]
    )
    assert lots == [
        Lot("M&M.NS", 7, 100.5),
        Lot("SBIN.BO", 10, 100.5),
        Lot("SUZLON.NS", 10, None),
        Lot("BAJAJ-AUTO.NS", 10, 100.5),
        Lot("LOAN.NS", 10, 100.5),
    ]
    assert "SGBMAR29-GB" in notes[0] and "LOAN" in notes[1]


@pytest.mark.parametrize("rows", [None, [{"exchange": "NSE"}], ["text"], []])
def test_unexpected_holdings(rows):
    with pytest.raises(BrokerError):
        broker.to_lots(rows)


def test_a_login_is_accepted_once(monkeypatch):
    logins = Logins()
    query = parse_qs(urlsplit(logins.start("my-key")).query)
    state = parse_qs(query["redirect_params"][0])["state"][0]
    logins.finish(state)
    for wrong in (state, "", "made-up"):
        with pytest.raises(BrokerError, match="not started here"):
            logins.finish(wrong)
    late = parse_qs(parse_qs(urlsplit(logins.start("k")).query)["redirect_params"][0])["state"][0]
    monkeypatch.setattr(broker, "LOGIN_SECONDS", -1)
    with pytest.raises(BrokerError):
        logins.finish(late)


def test_needs_both_keys(monkeypatch):
    monkeypatch.setenv("KITE_API_KEY", "k")
    monkeypatch.delenv("KITE_API_SECRET", raising=False)
    assert broker.keys() is None
    monkeypatch.setenv("KITE_API_SECRET", "s")
    assert broker.keys() == Keys("k", "s")
