"""Ollama client tests against a local fake HTTP server (no Ollama needed)."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modules.ollama_client import OllamaClient, OllamaError, normalize_host


class _State:
    payloads: list[tuple[str, dict]] = []


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # keep test output clean
        pass

    def _send(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, events: list[dict]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for event in events:
            self.wfile.write((json.dumps(event) + "\n").encode())
            self.wfile.flush()

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "qwen2.5:3b"}, {"name": "llama3:8b"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        _State.payloads.append((self.path, payload))

        if payload.get("model") == "missing:1b":
            self._send({"error": "model 'missing:1b' not found"}, 404)
            return

        if self.path == "/api/pull":
            self._stream(
                [
                    {"status": "pulling manifest"},
                    {"status": "downloading", "completed": 50, "total": 100},
                    {"status": "success"},
                ]
            )
            return

        if self.path == "/api/chat":
            self._stream(
                [
                    {"message": {"content": "Grounded "}, "done": False},
                    {"message": {"content": "answer"}, "done": False},
                    {"message": {"content": ""}, "done": True},
                ]
            )
            return

        self._send({"error": "unknown endpoint"}, 404)


@pytest.fixture()
def ollama_url():
    _State.payloads = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_normalize_host():
    assert normalize_host("127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert normalize_host("http://localhost:11434/") == "http://localhost:11434"
    assert normalize_host("") == "http://127.0.0.1:11434"


def test_list_models_and_availability(ollama_url):
    client = OllamaClient(host=ollama_url)
    assert client.list_models() == ["llama3:8b", "qwen2.5:3b"]
    assert client.is_available() is True
    assert client.has_model("qwen2.5:3b") is True
    assert client.has_model("mistral:7b") is False


def test_chat_streams_tokens_and_passes_options(ollama_url):
    client = OllamaClient(host=ollama_url, model="qwen2.5:3b")
    tokens: list[str] = []

    answer = client.chat(
        [{"role": "user", "content": "hi"}], temperature=0.25, num_ctx=2048,
        on_token=tokens.append,
    )

    assert answer == "Grounded answer"
    assert tokens == ["Grounded ", "answer"]

    path, payload = _State.payloads[-1]
    assert path == "/api/chat"
    assert payload["model"] == "qwen2.5:3b"
    assert payload["options"] == {"temperature": 0.25, "num_ctx": 2048}
    assert payload["stream"] is True


def test_chat_stop_event_returns_partial(ollama_url):
    client = OllamaClient(host=ollama_url)
    stop = threading.Event()

    def on_token(piece: str) -> None:
        stop.set()

    answer = client.chat([{"role": "user", "content": "hi"}], on_token=on_token, stop_event=stop)
    assert answer == "Grounded "


def test_missing_model_message_is_actionable(ollama_url):
    client = OllamaClient(host=ollama_url, model="missing:1b")
    with pytest.raises(OllamaError) as excinfo:
        client.chat([{"role": "user", "content": "hi"}])
    message = str(excinfo.value)
    assert "not installed" in message
    assert "ollama pull missing:1b" in message


def test_pull_model_reports_progress(ollama_url):
    client = OllamaClient(host=ollama_url)
    events: list[dict] = []

    assert client.pull_model(on_progress=events.append) == "qwen2.5:3b"
    assert [event["status"] for event in events] == [
        "pulling manifest",
        "downloading",
        "success",
    ]


def test_connection_refused_is_friendly():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    client = OllamaClient(host=f"http://127.0.0.1:{port}", timeout=2)
    with pytest.raises(OllamaError) as excinfo:
        client.list_models()
    assert "Cannot reach Ollama" in str(excinfo.value)
    assert client.is_available() is False
