"""
Streaming audio segmentation for near real-time transcription.

Why this module exists
----------------------
The first version of the app recorded *one second* of audio and sent that one
second to Whisper. Every call re-runs the whole encoder, so a 1 s chunk costs
almost as much as a 30 s chunk and the model never sees enough context to
produce a whole sentence. The result was transcription that fell further and
further behind playback, cut words in half and dropped audio entirely.

This module fixes the audio side of that:

* blocks from the capture threads are appended to a growing buffer (nothing is
  ever thrown away while the recogniser is busy),
* a light energy (VAD) check finds where speech actually stops, so a window is
  emitted when someone finishes a sentence - not on a fixed timer,
* windows are long enough for good accuracy (``target_seconds``) but capped
  (``max_seconds``) so latency stays bounded; the cap is placed on the quietest
  frame so it does not split a word,
* consecutive windows overlap by a few hundred milliseconds, so a word spoken
  across a boundary is heard twice rather than lost. ``merge_overlapping_text``
  removes that duplicate afterwards.

Everything here is pure numpy + standard library, so it is fully testable
without a sound card or a speech model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

try:  # numpy is a hard dependency of the audio path, but keep imports cheap
    import numpy as np
except Exception:  # pragma: no cover - only when numpy is missing entirely
    np = None  # type: ignore[assignment]


FRAME_SECONDS = 0.02  # 20 ms analysis frames for the energy check
MIN_SPEECH_SECONDS = 0.4  # below this a "window" is noise, not speech


@dataclass
class Window:
    """A piece of audio ready for the speech recogniser."""

    samples: object  # float32 numpy array, mono, TARGET_RATE
    start: float  # seconds since the stream started
    end: float
    is_final: bool = False

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)

    def __len__(self) -> int:  # convenient in tests
        return int(getattr(self.samples, "shape", (0,))[0])


@dataclass
class SegmenterStats:
    received_seconds: float = 0.0
    emitted_seconds: float = 0.0
    skipped_silence_seconds: float = 0.0
    windows: int = 0


def _as_mono(samples):
    array = np.asarray(samples, dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    return array.reshape(-1)


def frame_rms(samples, sample_rate: int = 16000, frame_seconds: float = FRAME_SECONDS):
    """Root-mean-square level of each analysis frame (a cheap energy VAD)."""
    array = _as_mono(samples)
    frame = max(int(sample_rate * frame_seconds), 1)
    count = array.shape[0] // frame
    if count == 0:
        if array.shape[0] == 0:
            return np.zeros(0, dtype="float32")
        return np.array([float(np.sqrt(np.mean(array * array)))], dtype="float32")
    trimmed = array[: count * frame].reshape(count, frame)
    return np.sqrt(np.mean(trimmed * trimmed, axis=1)).astype("float32")


class SpeechSegmenter:
    """Turn a stream of small audio blocks into overlapping speech windows.

    Parameters
    ----------
    min_seconds:
        Shortest useful window. Shorter speech is kept until more arrives.
    target_seconds:
        Preferred window length when a silence endpoint is found.
    max_seconds:
        Hard cap, so a long monologue still produces timely text.
    silence_seconds:
        How much quiet ends an utterance.
    overlap_seconds:
        Audio repeated at the start of the next window (later de-duplicated).
    energy_threshold:
        Frame RMS above which audio counts as speech (~ -44 dBFS).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        min_seconds: float = 1.0,
        target_seconds: float = 8.0,
        max_seconds: float = 14.0,
        silence_seconds: float = 0.45,
        overlap_seconds: float = 0.6,
        energy_threshold: float = 0.006,
        keep_trailing_silence: float = 0.25,
    ):
        if np is None:  # pragma: no cover
            raise RuntimeError("The streaming audio pipeline needs numpy.")

        self.sample_rate = int(sample_rate)
        self.min_seconds = max(float(min_seconds), 0.2)
        self.target_seconds = max(float(target_seconds), self.min_seconds)
        self.max_seconds = max(float(max_seconds), self.target_seconds)
        self.silence_seconds = max(float(silence_seconds), 0.1)
        self.overlap_seconds = max(float(overlap_seconds), 0.0)
        self.energy_threshold = float(energy_threshold)
        self.keep_trailing_silence = max(float(keep_trailing_silence), 0.0)

        self.stats = SegmenterStats()
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self._buffer = np.zeros(0, dtype="float32")
        self._buffer_start_sample = 0  # absolute index of _buffer[0]
        self._received_samples = 0
        self.stats = SegmenterStats()

    @property
    def buffered_seconds(self) -> float:
        return self._buffer.shape[0] / float(self.sample_rate)

    @property
    def received_seconds(self) -> float:
        return self._received_samples / float(self.sample_rate)

    # ------------------------------------------------------------------- feed
    def feed(self, block, is_final: bool = False) -> list[Window]:
        """Add audio and return every window that is complete now."""
        samples = _as_mono(block)
        if samples.shape[0] == 0:
            return self.flush() if is_final else []

        self._buffer = np.concatenate((self._buffer, samples))
        self._received_samples += samples.shape[0]
        self.stats.received_seconds = self.received_seconds

        windows = self._drain()
        if is_final:
            windows.extend(self.flush())
        return windows

    def flush(self) -> list[Window]:
        """Emit what is left (end of stream, or the user pressed Stop)."""
        if self._buffer.shape[0] == 0:
            return []
        window = self._build_window(0, self._buffer.shape[0], is_final=True)
        self._buffer = np.zeros(0, dtype="float32")
        self._buffer_start_sample = self._received_samples
        if window is None:
            return []
        return [window]

    def _drain(self) -> list[Window]:
        windows: list[Window] = []
        while True:
            window, cut = self._next_window()
            if cut <= 0:
                break
            if window is not None:
                windows.append(window)
                # Keep a short overlap so a word split by the cut is heard twice.
                keep_from = max(cut - self._overlap_samples(), 0)
            else:
                # Silence was dropped: nothing worth carrying forward.
                keep_from = cut
            self._buffer = self._buffer[keep_from:]
            self._buffer_start_sample += keep_from
        return windows

    def _overlap_samples(self) -> int:
        return int(self.overlap_seconds * self.sample_rate)

    def _next_window(self):
        """(window, cut_sample) for the next completed utterance, else (None, 0)."""
        length = self._buffer.shape[0]
        duration = length / float(self.sample_rate)
        if duration < self.min_seconds:
            return None, 0

        levels = frame_rms(self._buffer, self.sample_rate)
        voiced = levels > self.energy_threshold

        # 1) Silence endpoint: emit as soon as the speaker has stopped.
        if voiced.any():
            trailing = 0
            for value in reversed(voiced.tolist()):
                if value:
                    break
                trailing += 1
            trailing_seconds = trailing * FRAME_SECONDS
            if trailing_seconds >= self.silence_seconds:
                speech_samples = length - int(trailing_seconds * self.sample_rate)
                if speech_samples >= int(MIN_SPEECH_SECONDS * self.sample_rate):
                    # Keep a little breath after the last word, drop the long quiet.
                    cut = min(
                        speech_samples
                        + int(self.keep_trailing_silence * self.sample_rate),
                        length,
                    )
                    return self._build_window(0, cut, is_final=False), cut
                if trailing_seconds >= 1.0:
                    # A click or a chair creak followed by quiet: drop it, or a
                    # long silence would keep this buffer alive forever.
                    return None, length
                # Otherwise fall through: a real short answer ("yes", "no") may
                # still be completed by the next block.

        # 2) Hard cap: cut on the quietest frame so a word is not split.
        if duration >= self.max_seconds:
            window = int(FRAME_SECONDS * self.sample_rate)
            search_from = max(int((self.max_seconds - 2.5) * self.sample_rate), 0)
            search_to = max(int((self.max_seconds - 0.3) * self.sample_rate), search_from + window)
            search_to = min(search_to, length)
            segment = levels[search_from // window : search_to // window]
            if segment.size:
                quietest = int(segment.argmin()) + search_from // window
                cut = (quietest + 1) * window
            else:
                cut = length
            cut = max(cut, int(self.min_seconds * self.sample_rate))
            return self._build_window(0, cut, is_final=False), cut

        return None, 0

    def _build_window(self, start: int, stop: int, is_final: bool) -> Window | None:
        stop = min(max(stop, 0), self._buffer.shape[0])
        start = min(max(start, 0), stop)
        if stop - start <= 0:
            return None

        samples = self._buffer[start:stop]
        seconds = (stop - start) / float(self.sample_rate)
        peak = float(np.abs(samples).max()) if samples.shape[0] else 0.0

        # Pure silence is never sent to the recogniser: Whisper likes to invent
        # text ("Thank you for watching") when it hears nothing.
        if peak < self.energy_threshold * 0.75 or seconds < 0.25:
            self.stats.skipped_silence_seconds += seconds
            return None

        self.stats.emitted_seconds += seconds
        self.stats.windows += 1
        return Window(
            samples=samples,
            start=self._buffer_start_sample / float(self.sample_rate) + start / float(self.sample_rate),
            end=self._buffer_start_sample / float(self.sample_rate) + stop / float(self.sample_rate),
            is_final=is_final,
        )


# ---------------------------------------------------------------------------
# Text stitching
# ---------------------------------------------------------------------------
_PUNCT = re.compile(r"[^\w']+", re.UNICODE)
_WORD = re.compile(r"[a-z0-9']+", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def merge_overlapping_text(previous: str, new: str, max_overlap_words: int = 30) -> str:
    """Join two overlapping windows without repeating the shared words.

    Window N and window N+1 share ``overlap_seconds`` of audio, so their texts
    share a suffix/prefix. Find the longest such overlap and splice it once.
    """
    previous = (previous or "").strip()
    new = (new or "").strip()
    if not previous:
        return new
    if not new:
        return previous

    prev_words = previous.split()
    new_words = new.split()
    prev_keys = _words(previous)
    new_keys = _words(new)

    limit = min(len(prev_keys), len(new_keys), int(max_overlap_words))
    for size in range(limit, 0, -1):
        if prev_keys[-size:] == new_keys[:size]:
            return " ".join(prev_words + new_words[size:]).strip()
    return f"{previous} {new}".strip()


def collapse_repeats(text: str, min_words: int = 3, max_repeats: int = 1) -> str:
    """Remove the immediate loops Whisper sometimes produces.

    "the data was clean the data was clean the data was clean" -> one copy.
    """
    words = (text or "").split()
    if len(words) < min_words * 2:
        return (text or "").strip()

    keys = [word.lower().strip(".,!?;:") for word in words]
    for size in range(min(len(words) // 2, 12), min_words - 1, -1):
        index = 0
        while index + size <= len(words):
            block = keys[index : index + size]
            repeats = 1
            cursor = index + size
            while cursor + size <= len(words) and keys[cursor : cursor + size] == block:
                repeats += 1
                cursor += size
            if repeats > max_repeats:
                words = words[: index + size] + words[cursor:]
                keys = [word.lower().strip(".,!?;:") for word in words]
                continue
            index += 1
    return " ".join(words)


def clean_transcript_text(text: str) -> str:
    """Normalise recogniser output without changing the words."""
    cleaned = " ".join((text or "").split())
    cleaned = collapse_repeats(cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    return cleaned.strip()


def format_timestamp(seconds: float | None) -> str:
    """``83.4`` -> ``01:23`` (used in the transcript pane and exports)."""
    if seconds is None:
        return "--:--"
    total = int(max(float(seconds), 0.0))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass
class PaceTracker:
    """Measures whether transcription keeps up with playback.

    ``realtime_factor`` is transcribed audio seconds divided by elapsed wall
    time. Above 1.0 the pipeline is faster than the speaker.
    """

    window_seconds: float = 4.0
    clock: object = field(default=None)

    def __post_init__(self) -> None:
        if self.clock is None:
            import time

            self.clock = time.monotonic
        self.reset()

    def reset(self) -> None:
        self._started = None
        self._processed = 0.0

    def add(self, audio_seconds: float) -> None:
        if self._started is None:
            self._started = self.clock()
        self._processed += max(float(audio_seconds), 0.0)

    @property
    def processed(self) -> float:
        """Audio seconds the recogniser has finished."""
        return self._processed

    @property
    def elapsed(self) -> float:
        if self._started is None:
            return 0.0
        return max(self.clock() - self._started, 0.0)

    @property
    def realtime_factor(self) -> float:
        elapsed = self.elapsed
        if elapsed <= 0.0:
            return 0.0
        return self._processed / elapsed

    def state(self, backlog_seconds: float = 0.0) -> str:
        """LIVE / PROCESSING / FALLING BEHIND, for the status chip."""
        if self._started is None:
            return "IDLE"
        if backlog_seconds > 25.0 or (self.elapsed > self.window_seconds and self.realtime_factor < 0.8):
            return "FALLING BEHIND"
        if backlog_seconds > 6.0 or (self.elapsed > self.window_seconds and self.realtime_factor < 1.05):
            return "PROCESSING"
        return "LIVE"


def backlog_seconds(windows_waiting: int, average_window: float = 8.0) -> float:
    """Rough amount of audio still waiting for the recogniser."""
    return max(int(windows_waiting), 0) * max(float(average_window), 0.0)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard WER: substitutions + deletions + insertions over reference words.

    Used by the benchmark script and the tests; editing distance on words.
    """
    ref = _words(reference)
    hyp = _words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0

    previous = list(range(len(hyp) + 1))
    for row, ref_word in enumerate(ref, start=1):
        current = [row] + [0] * len(hyp)
        for column, hyp_word in enumerate(hyp, start=1):
            cost = 0 if ref_word == hyp_word else 1
            current[column] = min(
                previous[column] + 1,  # deletion
                current[column - 1] + 1,  # insertion
                previous[column - 1] + cost,  # substitution
            )
        previous = current
    return previous[len(hyp)] / float(len(ref))


def mean(values) -> float:
    values = [float(value) for value in values]
    if not values:
        return 0.0
    return math.fsum(values) / len(values)
