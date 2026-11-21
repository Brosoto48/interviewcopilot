"""
Minimal Ollama client (standard library only).

Ollama runs a local HTTP server on port 11434. We talk to it with
``urllib.request`` instead of a third-party library, which keeps the packaged
app smaller and avoids another dependency.

Four calls matter:

    GET  /api/tags    what models are installed
    POST /api/pull    download a model (streams progress)
    POST /api/chat    generate an answer (streams tokens)

Speed and cost levers used by the answer engine:

* ``num_predict`` caps how many tokens may be generated, so asking for a short
  answer really is short (and finishes sooner) instead of being trimmed later.
* ``keep_alive`` keeps the model in memory between questions, which removes the
  multi-second reload that used to happen on the first question after a pause.

Every failure becomes an ``OllamaError`` with a message a non-programmer can act
on ("Ollama is not running", "Model is not installed", ...). ``retryable`` marks
the ones that are worth trying again (timeouts, dropped connections, 5xx, rate
limits) so the answer pipeline can retry instead of giving up.
"""

from __future__ import annotations

import json
import logging
import socket
import urllib.error
import urllib.request
from typing import Any, Callable, Sequence

logger = logging.getLogger("interviewcopilot")

DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_TIMEOUT = 180.0
# Keep the model loaded for half an hour: an interview asks a question every
# few minutes, and reloading a model costs seconds.
DEFAULT_KEEP_ALIVE = "30m"


class OllamaError(RuntimeError):
    """Something went wrong talking to Ollama (already human-readable)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = bool(retryable)


def normalize_host(host: str | None) -> str:
    text = (host or DEFAULT_HOST).strip() or DEFAULT_HOST
    if not text.startswith(("http://", "https://")):
        text = "http://" + text
    return text.rstrip("/")


class OllamaClient:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.host = normalize_host(host)
        self.model = (model or DEFAULT_MODEL).strip()
        self.timeout = float(timeout)

    # -- low level ---------------------------------------------------------
    def _open(self, path: str, payload: dict | None = None, timeout: float | None = None):
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                body = json.loads(exc.read().decode("utf-8", "replace"))
                detail = str(body.get("error") or "")
            except Exception:  # noqa: BLE001 - best effort only
                detail = ""
            model = (payload or {}).get("model")
            if exc.code == 404 and model:
                raise OllamaError(
                    f"The model '{model}' is not installed.\n\n"
                    f"Open Settings and click 'Download model', or run:\n"
                    f"    ollama pull {model}"
                ) from exc
            if exc.code == 404:
                raise OllamaError(
                    "Ollama answered but this endpoint does not exist. "
                    "Update Ollama to version 0.1.24 or newer."
                ) from exc
            if exc.code == 429:
                raise OllamaError(
                    "Ollama is busy (it answered 'too many requests').\n\n"
                    "Close other programs using the model, or try again in a moment.",
                    retryable=True,
                ) from exc
            suffix = f": {detail}" if detail else ""
            # 5xx means the server had a problem, not that the request was wrong.
            raise OllamaError(
                f"Ollama returned HTTP {exc.code}{suffix}",
                retryable=exc.code >= 500,
            ) from exc
        except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OllamaError(
                f"Cannot reach Ollama at {self.host}.\n\n"
                "Is Ollama running? Start it from the Start menu (or run 'ollama serve') "
                f"and try again.\n\nDetails: {reason}",
                retryable=True,
            ) from exc

    @staticmethod
    def _events(response) -> list[dict[str, Any]]:
        """Read an NDJSON stream into a list of dicts (used where streaming is not needed)."""
        events: list[dict[str, Any]] = []
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    # -- read --------------------------------------------------------------
    def list_models(self) -> list[str]:
        with self._open("/api/tags", timeout=10) as response:
            data = json.load(response)
        models = data.get("models") or []
        names = [str(item.get("name", "")) for item in models if item.get("name")]
        return sorted(names)

    def is_available(self) -> bool:
        try:
            self.list_models()
        except OllamaError:
            return False
        return True

    def has_model(self, model: str | None = None) -> bool:
        wanted = (model or self.model).strip()
        try:
            models = self.list_models()
        except OllamaError:
            return False
        return any(name == wanted or name.startswith(wanted + ":") for name in models)

    def preload(self, keep_alive: str | None = DEFAULT_KEEP_ALIVE) -> bool:
        """Load the model into memory before the first question.

        Ollama loads a model on first use, which costs several seconds. Doing it
        when the interview screen opens (not when the first question arrives) is
        the single largest win for time-to-first-token. Never fatal: a missing
        model or a closed Ollama just returns False.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": "",
            "stream": False,
            "options": {"num_predict": 1},
        }
        if keep_alive:
            payload["keep_alive"] = str(keep_alive)
        try:
            with self._open("/api/generate", payload, timeout=120.0) as response:
                response.read()
            return True
        except Exception as exc:  # noqa: BLE001 - a warm-up must never fail the app
            logger.info("Model preload skipped: %s", exc)
            return False

    # -- model download ----------------------------------------------------
    def pull_model(
        self,
        model: str | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        timeout: float = 3600.0,
    ) -> str:
        """Download a model. ``on_progress`` receives each status event."""
        wanted = (model or self.model).strip()
        with self._open("/api/pull", {"model": wanted, "stream": True}, timeout=timeout) as response:
            for event in self._events(response):
                if event.get("error"):
                    raise OllamaError(f"Download failed: {event['error']}")
                if on_progress is not None:
                    on_progress(event)
        return wanted

    # -- generation --------------------------------------------------------
    def chat(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.4,
        num_ctx: int = 4096,
        on_token: Callable[[str], None] | None = None,
        stop_event=None,
        timeout: float | None = None,
        num_predict: int | None = None,
        keep_alive: str | None = DEFAULT_KEEP_ALIVE,
    ) -> str:
        """Send a chat request and stream the reply.

        ``num_predict`` limits the generated tokens so a short answer is quick.
        ``keep_alive`` keeps the model loaded between questions.

        Returns the full text. If ``stop_event`` is set mid-generation the
        partial text is returned (the UI keeps what was already shown).
        """
        options: dict[str, Any] = {
            "temperature": float(temperature),
            "num_ctx": int(num_ctx),
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "options": options,
        }
        if keep_alive:
            payload["keep_alive"] = str(keep_alive)

        parts: list[str] = []
        with self._open("/api/chat", payload, timeout=timeout or self.timeout) as response:
            for raw in response:
                if stop_event is not None and stop_event.is_set():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise OllamaError(str(event["error"]))
                content = (event.get("message") or {}).get("content") or ""
                if content:
                    parts.append(content)
                    if on_token is not None:
                        on_token(content)
                if event.get("done"):
                    break
        return "".join(parts)
