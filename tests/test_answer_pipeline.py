"""
Tests for the AI answer queue: ordering, cancellation, retries, no stale text.

A fake engine stands in for Ollama, so these run instantly and without a model.
"""

from __future__ import annotations

import threading
import time

import pytest

from modules.answer_pipeline import AnswerPipeline, is_retryable
from modules.performance import PerformanceMonitor


class TransientError(RuntimeError):
    retryable = True


class FatalError(RuntimeError):
    retryable = False


class Recorder:
    """Thread-safe collector for the callbacks the pipeline fires."""

    def __init__(self):
        self.lock = threading.Lock()
        self.tokens: list[tuple[int, str]] = []
        self.done: list[tuple[int, str]] = []
        self.errors: list[tuple[int, str]] = []
        self.status: list[tuple[int, str]] = []

    def on_token(self, request_id, piece):
        with self.lock:
            self.tokens.append((request_id, piece))

    def on_done(self, request_id, answer):
        with self.lock:
            self.done.append((request_id, answer))

    def on_error(self, request_id, message):
        with self.lock:
            self.errors.append((request_id, message))

    def on_status(self, request_id, message):
        with self.lock:
            self.status.append((request_id, message))

    def wait_done(self, timeout=3.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.done:
                    return True
            time.sleep(0.01)
        return False

    def tokens_for(self, request_id) -> list[str]:
        with self.lock:
            return [piece for rid, piece in self.tokens if rid == request_id]


class InstantEngine:
    def __init__(self, answer="An answer.", delay=0.0, fail_first: Exception | None = None):
        self.answer = answer
        self.delay = delay
        self.fail_first = fail_first
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def suggest(self, question, on_token=None, stop_event=None):
        with self.lock:
            self.calls.append(question)
            failure = self.fail_first
            self.fail_first = None
        if failure is not None:
            raise failure
        for piece in ("Useful ", "answer."):
            if stop_event is not None and stop_event.is_set():
                break
            if on_token is not None:
                on_token(piece)
            if self.delay:
                time.sleep(self.delay)
        return self.answer


def make_pipeline(engine, monitor=None, **kwargs):
    return AnswerPipeline(lambda: engine, monitor=monitor or PerformanceMonitor(), **kwargs)


def test_tokens_and_done_arrive_for_the_question():
    engine = InstantEngine("Useful answer.")
    recorder = Recorder()
    pipeline = make_pipeline(engine)
    try:
        request_id = pipeline.submit(
            "How do you test data quality?",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
            on_error=recorder.on_error,
        )
        assert request_id is not None
        assert recorder.wait_done()
        assert recorder.tokens_for(request_id) == ["Useful ", "answer."]
        assert recorder.done == [(request_id, "Useful answer.")]
        assert engine.calls == ["How do you test data quality?"]
    finally:
        pipeline.stop()


def test_a_new_question_cancels_the_running_one_and_never_shows_it():
    engine = InstantEngine("Late answer.", delay=0.03)
    recorder = Recorder()
    monitor = PerformanceMonitor()
    pipeline = make_pipeline(engine, monitor=monitor)
    try:
        first = pipeline.submit(
            "Tell me about your first project",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
        )
        deadline = time.time() + 2
        while time.time() < deadline and not recorder.tokens_for(first):
            time.sleep(0.01)

        recorder.tokens.clear()
        second = pipeline.submit(
            "And what was the result?",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
        )
        assert second is not None and second != first
        assert recorder.wait_done()

        with recorder.lock:
            done_ids = [rid for rid, _answer in recorder.done]
            late_tokens = [piece for rid, piece in recorder.tokens if rid == first]
        assert done_ids == [second]  # the outdated answer was discarded
        assert late_tokens == []
        assert monitor.snapshot()["counters"].get("superseded", 0) >= 1
    finally:
        pipeline.stop()


def test_only_the_newest_waiting_question_is_answered():
    engine = InstantEngine(delay=0.02)
    pipeline = make_pipeline(engine)
    try:
        pipeline.submit("Question one about SQL")
        pipeline.submit("Question two about Excel")
        pipeline.submit("Question three about Power BI")
        deadline = time.time() + 3
        while time.time() < deadline and pipeline.busy:
            time.sleep(0.01)
        assert engine.calls[-1] == "Question three about Power BI"
        assert "Question one about SQL" not in engine.calls[1:]
    finally:
        pipeline.stop()


def test_the_same_question_twice_is_ignored():
    engine = InstantEngine()
    monitor = PerformanceMonitor()
    pipeline = make_pipeline(engine, monitor=monitor)
    try:
        first = pipeline.submit("What is your notice period?")
        assert first is not None
        assert pipeline.submit("what is your notice period") is None
        assert pipeline.duplicates == 1
    finally:
        pipeline.stop()


def test_a_transient_failure_is_retried_and_succeeds():
    engine = InstantEngine("Recovered answer.", fail_first=TransientError("timed out"))
    recorder = Recorder()
    monitor = PerformanceMonitor()
    pipeline = make_pipeline(engine, monitor=monitor, max_retries=2, retry_delay=0.01)
    try:
        request_id = pipeline.submit(
            "Describe a difficult stakeholder",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
            on_error=recorder.on_error,
            on_status=recorder.on_status,
        )
        assert recorder.wait_done(timeout=5.0)
        assert recorder.done == [(request_id, "Recovered answer.")]
        assert recorder.errors == []
        assert len(engine.calls) == 2
        data = monitor.snapshot()
        assert data["counters"].get("retries", 0) == 1
        assert data["counters"].get("failures", 0) == 0
    finally:
        pipeline.stop()


def test_a_permanent_failure_is_reported_without_retrying():
    engine = InstantEngine(fail_first=FatalError("The model 'qwen2.5:3b' is not installed."))
    recorder = Recorder()
    monitor = PerformanceMonitor()
    pipeline = make_pipeline(engine, monitor=monitor, max_retries=3, retry_delay=0.01)
    try:
        pipeline.submit(
            "How do you measure data quality?",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
            on_error=recorder.on_error,
        )
        deadline = time.time() + 3
        while time.time() < deadline and not recorder.errors:
            time.sleep(0.01)
        assert recorder.errors and "not installed" in recorder.errors[0][1]
        assert len(engine.calls) == 1
        assert monitor.snapshot()["counters"].get("failures", 0) == 1
    finally:
        pipeline.stop()


def test_the_retry_button_asks_the_last_question_again():
    engine = InstantEngine("Second try answer.", fail_first=FatalError("boom"))
    recorder = Recorder()
    pipeline = make_pipeline(engine)
    try:
        pipeline.submit(
            "What is your greatest strength?",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
            on_error=recorder.on_error,
        )
        deadline = time.time() + 3
        while time.time() < deadline and not recorder.errors:
            time.sleep(0.01)

        retried = pipeline.retry()
        assert retried is not None
        assert recorder.wait_done()
        assert recorder.done[-1][1] == "Second try answer."
        assert pipeline.last_question == "What is your greatest strength?"
    finally:
        pipeline.stop()


def test_cancel_keeps_the_partial_text_and_stops_the_stream():
    engine = InstantEngine(delay=0.05)
    recorder = Recorder()
    pipeline = make_pipeline(engine)
    try:
        request_id = pipeline.submit(
            "Walk me through your resume",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
        )
        deadline = time.time() + 2
        while time.time() < deadline and not recorder.tokens_for(request_id):
            time.sleep(0.01)
        pipeline.cancel()
        time.sleep(0.4)
        with recorder.lock:
            assert recorder.done == []  # a cancelled answer is never "finished"
        assert recorder.tokens_for(request_id)  # what was shown is kept
    finally:
        pipeline.stop()


def test_stop_ends_the_worker_thread():
    pipeline = make_pipeline(InstantEngine())
    pipeline.submit("Anything at all?")
    pipeline.stop(timeout=2.0)
    assert pipeline.busy is False


def test_metrics_measure_time_to_first_token_and_total_time():
    engine = InstantEngine("Answer.", delay=0.02)
    monitor = PerformanceMonitor()
    pipeline = make_pipeline(engine, monitor=monitor)
    try:
        recorder = Recorder()
        pipeline.submit(
            "How do you prioritise work?",
            on_token=recorder.on_token,
            on_done=recorder.on_done,
            detected_at=time.monotonic() - 0.5,
        )
        assert recorder.wait_done()
        data = monitor.snapshot()
        assert data["timings"]["first_token"]["count"] == 1
        assert data["timings"]["answer"]["count"] == 1
        assert data["timings"]["ai_start_delay"]["last"] >= 0.4
        assert "AI first token" in monitor.report()
    finally:
        pipeline.stop()


@pytest.mark.parametrize(
    "message,expected",
    [
        ("Cannot reach Ollama at http://127.0.0.1:11434 ... timed out", True),
        ("Ollama returned HTTP 503: overloading", True),
        ("HTTP 429 rate limit", True),
        ("The model 'qwen2.5:3b' is not installed.", False),
        ("Ollama answered but this endpoint does not exist.", False),
    ],
)
def test_only_temporary_failures_are_retryable(message, expected):
    assert is_retryable(RuntimeError(message), message) is expected
