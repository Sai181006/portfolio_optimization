"""The summary client against a real local HTTP server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_explain import METRICS, VERDICT

from portopt import explain


@pytest.fixture
def server():
    state = {"status": 200, "reply": "", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.headers.get("Authorization"), body))
            message = {"role": "assistant", "content": state["reply"]}
            payload = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    yield state
    httpd.shutdown()
    httpd.server_close()


def summarize(server, monkeypatch):
    monkeypatch.setenv("PORTOPT_LLM_URL", server["url"])
    monkeypatch.setenv("PORTOPT_LLM_MODEL", "local-model")
    monkeypatch.setenv("PORTOPT_LLM_KEY", "test-key")
    return explain.summarize(METRICS, VERDICT, "Nothing was proven.")


def test_request_and_reply_over_http(server, monkeypatch):
    server["reply"] = "Risk parity scored 0.80."
    text, source = summarize(server, monkeypatch)
    assert text == "Risk parity scored 0.80."
    assert "AI generated" in source
    authorization, body = server["requests"][0]
    assert authorization == "Bearer test-key"
    assert body["model"] == "local-model"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_server_error_falls_back(server, monkeypatch):
    server["status"] = 500
    assert summarize(server, monkeypatch)[1] == "rules"


def test_empty_reply_falls_back(server, monkeypatch):
    server["reply"] = ""
    assert summarize(server, monkeypatch)[1] == "rules"
