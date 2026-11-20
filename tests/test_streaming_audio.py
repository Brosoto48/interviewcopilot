"""
Tests for the streaming audio pipeline: silence endpoints, overlap, backlog and
whole synthetic interviews.

The audio is synthetic and no recogniser is needed, so this runs in CI without a
sound card or a downloaded model.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from modules.streaming import (
    SpeechSegmenter,
    clean_transcript_text,
    merge_overlapping_text,
    word_error_rate,
)

RATE = 16000


def speech(seconds: float = 0.25, amplitude: float = 0.12) -> np.ndarray:
    """A tone loud enough to count as speech for the energy VAD."""
    count = int(RATE * seconds)
    t = np.arange(count, dtype="float32") / RATE
    return (amplitude * np.sin(2 * np.pi * 180 * t)).astype("float32")


def quiet(seconds: float = 0.25) -> np.ndarray:
    return np.zeros(int(RATE * seconds), dtype="float32")


def feed(segmenter: SpeechSegmenter, blocks) -> list:
    windows = []
    for block in blocks:
        windows.extend(segmenter.feed(block))
    return windows


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def test_a_window_is_emitted_when_the_speaker_pauses():
    segmenter = SpeechSegmenter()
    windows = feed(segmenter, [speech()] * 8 + [quiet()] * 4)

    assert len(windows) == 1
    assert windows[0].start == pytest.approx(0.0, abs=0.01)
    assert windows[0].duration >= 2.0
    assert windows[0].is_final is False


def test_silence_is_never_sent_to_the_recogniser():
    segmenter = SpeechSegmenter()
    assert feed(segmenter, [quiet()] * 80) == []  # 20 s of quiet
    assert segmenter.stats.skipped_silence_seconds > 10

    windows = feed(segmenter, [speech()] * 8 + [quiet()] * 3)
    assert len(windows) == 1


def test_a_short_answer_survives():
    segmenter = SpeechSegmenter()
    windows = feed(segmenter, [speech()] * 2 + [quiet()] * 4)
    assert len(windows) == 1 and windows[0].duration >= 0.5


@pytest.mark.parametrize("blocks", [3, 5])
def test_stop_delivers_the_tail_of_a_sentence(blocks):
    segmenter = SpeechSegmenter()
    feed(segmenter, [speech()] * blocks)  # still talking when Stop is pressed

    tail = segmenter.flush()
    assert len(tail) == 1
    assert tail[0].is_final is True
    assert tail[0].duration == pytest.approx(blocks * 0.25, abs=0.05)


def test_a_long_monologue_is_cut_into_bounded_overlapping_windows():
    segmenter = SpeechSegmenter(max_seconds=14.0)
    windows = feed(segmenter, [speech()] * 160)  # 40 s without a pause

    assert len(windows) >= 3
    for window in windows:
        assert window.duration <= 14.05
    for earlier, later in zip(windows, windows[1:]):
        assert later.start <= earlier.end  # overlap, never a hole
        assert later.start > earlier.start


def test_no_speech_is_lost_across_a_long_interview():
    """30 minutes of talking and pausing: every window is contiguous and short."""
    segmenter = SpeechSegmenter()
    windows = []
    for _minute in range(30):
        for _turn in range(10):
            windows.extend(feed(segmenter, [speech()] * 12))  # 3 s
            windows.extend(feed(segmenter, [quiet()] * 4))  # 1 s pause
    windows.extend(segmenter.flush())

    assert windows
    assert segmenter.stats.emitted_seconds >= 900 * 0.95
    for earlier, later in zip(windows, windows[1:]):
        assert later.start <= earlier.end + 0.001
    assert max(window.duration for window in windows) <= 14.05


def test_segmentation_costs_a_tiny_fraction_of_the_audio_it_handles():
    segmenter = SpeechSegmenter()
    started = time.perf_counter()
    for _ in range(120):  # 5 minutes
        feed(segmenter, [speech()] * 12)
        feed(segmenter, [quiet()] * 4)
    elapsed = time.perf_counter() - started

    assert elapsed < (5 * 60) / 20.0
    assert segmenter.buffered_seconds <= 15.0  # memory stays bounded


def test_timestamps_are_absolute_and_monotonic():
    segmenter = SpeechSegmenter()
    windows = feed(segmenter, [speech()] * 8 + [quiet()] * 4)
    windows += feed(segmenter, [speech()] * 8 + [quiet()] * 4)

    assert len(windows) == 2
    assert windows[0].end <= windows[1].end
    assert windows[1].start > 0


# ---------------------------------------------------------------------------
# Whole pipeline: 5 minutes, a long pause, no lost words
# ---------------------------------------------------------------------------
def _script(minutes: int, long_pause_at: int | None = None):
    """Words with timings: 12 words (0.4 s each), then a 1 s pause."""
    words, reference, t = [], [], 0.0
    for utterance in range(minutes * 6):
        if long_pause_at is not None and utterance == long_pause_at:
            t += 30.0  # video paused / nobody spoke
        for _ in range(12):
            word = f"w{len(words)}"
            words.append((word, t, t + 0.35))
            reference.append(word)
            t += 0.4
        t += 1.0
    return words, " ".join(reference)


def _audio(words, total_seconds: float):
    blocks = []
    for index in range(int(total_seconds / 0.25) + 1):
        start, end = index * 0.25, index * 0.25 + 0.25
        speaking = any(ws < end and we > start for _, ws, we in words)
        blocks.append(speech() if speaking else quiet())
    return blocks


def _pipeline(blocks, words):
    segmenter = SpeechSegmenter()
    windows = []
    for block in blocks:
        windows.extend(segmenter.feed(block))
    windows.extend(segmenter.flush())

    stitched = ""
    for window in windows:
        inside = [w for w, ws, _we in words if window.start <= ws < window.end]
        if inside:
            stitched = merge_overlapping_text(stitched, " ".join(inside))
    return clean_transcript_text(stitched), windows


def test_a_five_minute_interview_keeps_every_word_in_order():
    words, reference = _script(5)
    transcript, windows = _pipeline(_audio(words, 305.0), words)

    assert transcript.split() == reference.split()
    assert word_error_rate(reference, transcript) == 0.0
    assert max(window.duration for window in windows) <= 14.05


def test_a_thirty_minute_interview_also_keeps_every_word():
    words, reference = _script(30)
    transcript, windows = _pipeline(_audio(words, 30 * 60 + 5.0), words)

    assert word_error_rate(reference, transcript) == 0.0
    assert len(windows) > 100


def test_a_long_pause_does_not_lose_the_rest_of_the_interview():
    words, reference = _script(5, long_pause_at=3)
    transcript, window_list = _pipeline(_audio(words, 5 * 60 + 40.0), words)

    assert transcript.split() == reference.split()
    assert len(window_list) >= 25
