"""
The AI answer queue: one question at a time, newest wins, stale answers dropped.

Why a queue instead of a thread per question: the local model handles one
request at a time anyway, and when the interviewer starts a new question the
previous answer is worthless. Sending both would make the useful one slower and
risk the old answer painting over the new one on screen.

Rules implemented here (all testable without Qt, a model or a database):

* ``submit`` starts generating immediately and returns a request id.
* A newer question cancels the one in flight (partial text stops arriving) and
  replaces any question that was still waiting.
* Callbacks carry the request id, and a callback from an outdated request is
  never invoked - so an old answer can never overwrite a newer one.
* Temporary failures (timeout, connection reset, HTTP 5xx, rate limit) are
  retried a small number of times with a growing delay; permanent ones (model
  missing) fail immediately with the client's own human-readable message.
* Every attempt is measured: request start delay, time to first token, total
  answer time, failures, retries and superseded requests.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable

from modules.performance import PerformanceMonitor

TokenCallback = Callable[[int, str], None]
ResultCallback = Callable[[int, str], None]
StatusCallback = Callable[[int, str], None]

# Failures that are worth retrying: the connection dropped, the model server
# was briefly busy, or a proxy returned a 5xx. A missing model is NOT retryable -
# only downloading it helps, and retrying would just delay the message.
_TRANSIENT_MARKERS = (
    "timed out",
    "timeout",
    "temporarily",
    "connection reset",
    "connection aborted",
    "connection refused",
    "broken pipe",
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "rate limit",
    "too many requests",
    "overloaded",
)


def is_retryable(error: Exception, message: str) -> bool:
    """True when trying the same request again could reasonably succeed."""
    explicit = getattr(error, "retryable", None)
    if isinstance(explicit, bool):
        return explicit
    lowered = (message or "").lower()
    return any(marker in lowered for marker in _TRANSIENT_MARKERS)


def _question_key(text: str) -> str:
    """Lowercase words only, so "How do you ...?" and "how do you" match."""
    cleaned = " ".join((text or "").lower().split())
    return "".join(character for character in cleaned if character.isalnum() or character == " ")


@dataclass
class AnswerRequest:
    id: int
    question: str
    detected_at: float
    on_token: TokenCallback | None = None
    on_done: ResultCallback | None = None
    on_error: ResultCallback | None = None
    on_status: StatusCallback | None = None
    cancelled: bool = field(default=False)
    attempts: int = 0


class AnswerPipeline:
    """Serialize AI generation, cancel outdated work, never show stale answers."""

    def __init__(
        self,
        engine_provider: Callable[[], Any],
        monitor: PerformanceMonitor | None = None,
        max_retries: int = 2,
        retry_delay: float = 0.6,
        rate_limit_delay: float = 2.5,
        duplicate_window: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
        thread_name: str = "answer-pipeline",
    ):
        self._engine_provider = engine_provider
        self.monitor = monitor or PerformanceMonitor()
        self.max_retries = max(int(max_retries), 0)
        self.retry_delay = max(float(retry_delay), 0.0)
        self.rate_limit_delay = max(float(rate_limit_delay), 0.0)
        self.duplicate_window = max(float(duplicate_window), 0.0)
        self._clock = clock
        self._thread_name = thread_name

        self._condition = threading.Condition()
        self._worker: threading.Thread | None = None
        self._pending: AnswerRequest | None = None
        self._current: AnswerRequest | None = None
        self._stop_current: threading.Event | None = None
        self._closed = False
        self._counter = 0
        self._last_key = ""
        self._last_at = 0.0
        self._last_request: AnswerRequest | None = None
        self.duplicates = 0

    # ------------------------------------------------------------------ API
    def start(self) -> None:
        with self._condition:
            if self._worker is not None and self._worker.is_alive():
                return
            self._closed = False
            self._worker = threading.Thread(
                target=self._loop, name=self._thread_name, daemon=True
            )
            self._worker.start()

    def stop(self, timeout: float = 2.0) -> None:
        with self._condition:
            self._closed = True
            if self._current is not None:
                self._current.cancelled = True
            if self._stop_current is not None:
                self._stop_current.set()
            self._pending = None
            self._condition.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout)

    def submit(
        self,
        question: str,
        on_token: TokenCallback | None = None,
        on_done: ResultCallback | None = None,
        on_error: ResultCallback | None = None,
        on_status: StatusCallback | None = None,
        detected_at: float | None = None,
    ) -> int | None:
        """Queue a question. Returns the request id, or None for a duplicate."""
        cleaned = " ".join((question or "").split()).strip()
        if not cleaned:
            return None

        now = self._clock()
        key = _question_key(cleaned)
        with self._condition:
            if key and key == self._last_key and (now - self._last_at) <= self.duplicate_window:
                self.duplicates += 1
                self.monitor.count("duplicates")
                return None
            if self._is_same_as_active(key):
                self.duplicates += 1
                self.monitor.count("duplicates")
                return None

            self._last_key = key
            self._last_at = now
            self._counter += 1
            request = AnswerRequest(
                id=self._counter,
                question=cleaned,
                detected_at=float(detected_at if detected_at is not None else now),
                on_token=on_token,
                on_done=on_done,
                on_error=on_error,
                on_status=on_status,
            )
            # Keeping only the newest waiting question is intentional: an answer
            # to a question that has already been replaced is useless.
            if self._pending is not None:
                self.monitor.record_superseded()
            if self._current is not None:
                self._current.cancelled = True
                if self._stop_current is not None:
                    self._stop_current.set()
                self.monitor.record_superseded()
            self._pending = request
            self._last_request = request
            self._condition.notify_all()

        self.start()
        return request.id

    def retry(self) -> int | None:
        """Queue the last question again (for the Retry button)."""
        with self._condition:
            previous = self._last_request
        if previous is None:
            return None
        # Allow the same question through the duplicate guard.
        with self._condition:
            self._last_key = ""
        return self.submit(
            previous.question,
            on_token=previous.on_token,
            on_done=previous.on_done,
            on_error=previous.on_error,
            on_status=previous.on_status,
        )

    def cancel(self) -> None:
        """Stop generating: keep what was already displayed."""
        with self._condition:
            if self._current is not None:
                self._current.cancelled = True
            if self._stop_current is not None:
                self._stop_current.set()
            self._pending = None

    # -------------------------------------------------------------- queries
    @property
    def busy(self) -> bool:
        with self._condition:
            return self._current is not None or self._pending is not None

    @property
    def current_question(self) -> str:
        with self._condition:
            request = self._pending or self._current
            return request.question if request is not None else ""

    @property
    def last_question(self) -> str:
        with self._condition:
            return self._last_request.question if self._last_request is not None else ""

    # ------------------------------------------------------------ internals
    def _is_same_as_active(self, key: str) -> bool:
        if not key:
            return False
        for request in (self._pending, self._current):
            if request is None:
                continue
            other = _question_key(request.question)
            if not other:
                continue
            if other == key:
                return True
            if key in other or other in key:
                return True
            if SequenceMatcher(None, key, other).ratio() >= 0.9:
                return True
        return False

    def _is_current(self, request: AnswerRequest) -> bool:
        with self._condition:
            return not request.cancelled and (self._current is request or self._pending is request)

    def _emit_status(self, request: AnswerRequest, message: str) -> None:
        if request.on_status is not None and self._is_current(request):
            request.on_status(request.id, message)

    def _loop(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait(0.5)
                if self._pending is None:
                    if self._closed:
                        return
                    continue
                request = self._pending
                self._pending = None
                self._current = request
                stop = threading.Event()
                self._stop_current = stop

            try:
                self._run(request, stop)
            except Exception as exc:  # noqa: BLE001 - a worker must never die
                message = str(exc).strip() or exc.__class__.__name__
                self.monitor.record_failure(message)
                if request.on_error is not None and self._is_current(request):
                    request.on_error(request.id, message)
            finally:
                with self._condition:
                    if self._current is request:
                        self._current = None
                    if self._stop_current is stop:
                        self._stop_current = None

    def _wait_before_retry(self, request: AnswerRequest, delay: float) -> bool:
        """Sleep, but wake immediately if the request became outdated."""
        deadline = self._clock() + delay
        with self._condition:
            while True:
                if not self._is_current(request):
                    return False
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return True
                self._condition.wait(min(remaining, 0.1))

    def _run(self, request: AnswerRequest, stop: threading.Event) -> None:
        delay = self.retry_delay
        while True:
            request.attempts += 1
            if not self._is_current(request):
                return

            try:
                engine = self._engine_provider()
            except Exception as exc:  # noqa: BLE001
                message = str(exc).strip() or exc.__class__.__name__
                self.monitor.record_failure(message)
                if request.on_error is not None and self._is_current(request):
                    request.on_error(request.id, message)
                return

            started = self._clock()
            self.monitor.record_ai_start(max(started - request.detected_at, 0.0))
            self._emit_status(request, "Generating ...")
            first_token = {"at": 0.0}

            def on_token(piece: str) -> None:
                if not self._is_current(request):
                    return
                if not first_token["at"]:
                    first_token["at"] = self._clock()
                    self.monitor.record_first_token(first_token["at"] - started)
                if request.on_token is not None:
                    request.on_token(request.id, piece)

            error: Exception | None = None
            answer = ""
            try:
                answer = engine.suggest(request.question, on_token=on_token, stop_event=stop)
            except Exception as exc:  # noqa: BLE001 - classified below
                error = exc

            if not self._is_current(request):
                # Superseded or cancelled: discard, never show it.
                return

            if error is None:
                self.monitor.record_answer(self._clock() - started)
                if request.on_done is not None:
                    request.on_done(request.id, (answer or "").strip())
                return

            message = str(error).strip() or error.__class__.__name__
            retryable = is_retryable(error, message)
            if retryable and request.attempts <= self.max_retries and not stop.is_set():
                self.monitor.record_retry()
                self._emit_status(
                    request,
                    f"Connection problem, retrying ({request.attempts} of {self.max_retries}) ...",
                )
                if not self._wait_before_retry(request, delay):
                    return
                delay = min(delay * 2 or 0.5, 5.0)
                continue

            self.monitor.record_failure(message)
            if request.on_error is not None:
                request.on_error(request.id, message)
            return
