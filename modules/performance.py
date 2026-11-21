"""
Internal performance measurements.

Every stage of the pipeline reports what it cost, so the Live page can answer
"why is the answer slow?" with numbers instead of guesses. Nothing here touches
Qt, the network or the disk: it is a thread-safe bag of samples plus a resource
probe, which makes it easy to test and impossible to slow the interview down.

The monitor is deliberately cheap: a bounded deque per metric (the last 200
samples) and integer counters, all behind one lock.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any, Callable

# How many samples per metric we keep. Enough to average across an interview
# without growing without bound during a three hour call.
SAMPLE_WINDOW = 200

# Human labels used by the debug panel, in display order.
_LABELS: tuple[tuple[str, str, str], ...] = (
    ("queue_wait", "Audio waiting in the queue", "s"),
    ("transcription", "Transcription per window", "s"),
    ("transcription_rtf", "Transcription speed", "x realtime"),
    ("detection", "Question detection", "s"),
    ("ai_start_delay", "Question complete -> AI request", "s"),
    ("first_token", "AI time to first token", "s"),
    ("answer", "AI total answer time", "s"),
)


def process_memory_mb() -> float | None:
    """Resident memory of this process in MB (None when it cannot be read)."""
    if os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes as wt

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:  # noqa: BLE001 - measurement must never break the app
            return None
        return None

    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports kilobytes, macOS bytes.
        divisor = 1024.0 if os.uname().sysname != "Darwin" else (1024.0 * 1024.0)
        return float(peak) / divisor
    except Exception:  # noqa: BLE001
        return None


def process_cpu_seconds() -> float:
    """CPU time used by this process so far (works on Windows and Linux)."""
    return time.process_time()


class PerformanceMonitor:
    """Collects per-stage timings, counters and resource samples."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        window: int = SAMPLE_WINDOW,
    ):
        self._clock = clock
        self._window = max(int(window), 1)
        self._lock = threading.Lock()
        self._series: dict[str, deque] = {}
        self._counters: dict[str, int] = {}
        self._values: dict[str, Any] = {}
        self._last_cpu: tuple[float, float] | None = None
        self._cpu_percent = 0.0

    # -- recording ---------------------------------------------------------
    def add(self, name: str, value: float) -> None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return
        if number < 0:
            return
        with self._lock:
            series = self._series.get(name)
            if series is None:
                series = deque(maxlen=self._window)
                self._series[name] = series
            series.append(number)

    def count(self, name: str, by: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + int(by)

    def set_value(self, name: str, value: Any) -> None:
        with self._lock:
            self._values[name] = value

    # -- convenience wrappers ---------------------------------------------
    def record_queue_wait(self, seconds: float) -> None:
        self.add("queue_wait", seconds)

    def record_transcription(self, seconds: float, audio_seconds: float) -> None:
        self.add("transcription", seconds)
        if seconds > 0 and audio_seconds > 0:
            self.add("transcription_rtf", audio_seconds / seconds)

    def record_detection(self, seconds: float) -> None:
        self.add("detection", seconds)

    def record_ai_start(self, seconds: float) -> None:
        self.add("ai_start_delay", seconds)

    def record_first_token(self, seconds: float) -> None:
        self.add("first_token", seconds)

    def record_answer(self, seconds: float) -> None:
        self.add("answer", seconds)
        self.count("answers")

    def record_failure(self, message: str | None = None) -> None:
        self.count("failures")
        if message:
            self.set_value("last_error", str(message).splitlines()[0][:200])

    def record_retry(self) -> None:
        self.count("retries")

    def record_superseded(self) -> None:
        self.count("superseded")

    def set_backlog(self, seconds: float) -> None:
        self.set_value("backlog_seconds", max(float(seconds), 0.0))

    def set_state(self, state: str) -> None:
        self.set_value("state", str(state))

    def set_dropped(self, seconds: float) -> None:
        self.set_value("dropped_seconds", max(float(seconds), 0.0))

    # -- reading -----------------------------------------------------------
    def _stats(self, name: str) -> dict[str, float]:
        series = self._series.get(name)
        if not series:
            return {"avg": 0.0, "max": 0.0, "last": 0.0, "count": 0}
        return {
            "avg": sum(series) / len(series),
            "max": max(series),
            "last": series[-1],
            "count": len(series),
        }

    def _sample_resources(self) -> None:
        now = self._clock()
        cpu = process_cpu_seconds()
        if self._last_cpu is not None:
            previous_cpu, previous_wall = self._last_cpu
            wall = max(now - previous_wall, 1e-6)
            # One process cannot use more than 100% per core; normalise by the
            # core count so the number is comparable to Task Manager.
            cores = max(os.cpu_count() or 1, 1)
            percent = (cpu - previous_cpu) / wall / cores * 100.0
            self._cpu_percent = max(min(percent, 100.0), 0.0)
        self._last_cpu = (cpu, now)

    def snapshot(self) -> dict[str, Any]:
        self._sample_resources()
        with self._lock:
            data: dict[str, Any] = {
                "timings": {name: self._stats(name) for name, _label, _unit in _LABELS},
                "counters": dict(self._counters),
                "values": dict(self._values),
                "cpu_percent": self._cpu_percent,
                "memory_mb": process_memory_mb(),
            }
        answers = data["counters"].get("answers", 0)
        failures = data["counters"].get("failures", 0)
        attempts = answers + failures
        data["failure_rate"] = (failures / attempts * 100.0) if attempts else 0.0
        return data

    def report(self) -> str:
        """A compact multi-line summary for the debug panel."""
        data = self.snapshot()
        timings = data["timings"]
        lines = [
            f"State: {data['values'].get('state', 'IDLE')}   "
            f"Audio backlog: {data['values'].get('backlog_seconds', 0.0):.1f}s   "
            f"Audio waiting: {timings['queue_wait']['avg']:.2f}s avg",
            f"Transcription: {timings['transcription']['avg']:.2f}s per window "
            f"(max {timings['transcription']['max']:.2f}s), "
            f"{timings['transcription_rtf']['avg']:.1f}x realtime",
            f"Question detection: {timings['detection']['avg'] * 1000:.0f} ms",
            f"AI first token: {timings['first_token']['avg']:.2f}s avg "
            f"(max {timings['first_token']['max']:.2f}s)",
            f"AI full answer: {timings['answer']['avg']:.2f}s avg "
            f"(max {timings['answer']['max']:.2f}s), "
            f"request start delay {timings['ai_start_delay']['avg'] * 1000:.0f} ms",
            f"Answers: {data['counters'].get('answers', 0)}   "
            f"Failed requests: {data['counters'].get('failures', 0)} "
            f"({data['failure_rate']:.0f}%)   "
            f"Retries: {data['counters'].get('retries', 0)}   "
            f"Superseded: {data['counters'].get('superseded', 0)}",
        ]
        memory = data["memory_mb"]
        cpu = data["cpu_percent"]
        lines.append(
            f"CPU: {cpu:.0f}%   RAM: {memory:.0f} MB" if memory is not None else f"CPU: {cpu:.0f}%"
        )
        dropped = data["values"].get("dropped_seconds", 0.0)
        if dropped:
            lines.append(f"Audio that could not be transcribed: {dropped:.0f}s")
        last_error = data["values"].get("last_error")
        if last_error:
            lines.append(f"Last AI error: {last_error}")
        return "\n".join(lines)

    def reset(self) -> None:
        with self._lock:
            self._series.clear()
            self._counters.clear()
            self._values.clear()
            self._last_cpu = None
            self._cpu_percent = 0.0
