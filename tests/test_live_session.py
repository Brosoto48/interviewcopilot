"""Tests for audio/transcription plumbing and the live session pipeline."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

from modules.audio_capture import CaptureConfig, list_input_devices
from modules.live_session import CANDIDATE, INTERVIEWER, LiveSession, NoAnswerEngine
from modules.question_detector import QuestionDetector
from modules.transcriber import Transcriber, TranscriptionError

HAS_SOUNDDEVICE = importlib.util.find_spec("sounddevice") is not None
HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None


class FakeModel:
    def __init__(self, pieces: list[str]):
        self.pieces = pieces
        self.calls: list[dict] = []

    def transcribe(self, audio, **options):
        call = dict(options)
        call["audio"] = audio
        self.calls.append(call)
        segments = [SimpleNamespace(text=piece) for piece in self.pieces]
        return segments, SimpleNamespace(
            language=options.get("language"), duration=0.0, duration_after_vad=0.0
        )


class FakeEngine:
    def __init__(self):
        self.asked: list[str] = []

    def suggest(self, question, on_token=None, stop_event=None):
        self.asked.append(question)
        if on_token:
            on_token("Suggested ")
            on_token("answer")
        return "Suggested answer"


def test_capture_config_block_frames():
    config = CaptureConfig(sample_rate=16000, block_seconds=0.5)
    assert config.block_frames == 8000


@pytest.mark.skipif(HAS_SOUNDDEVICE, reason="sounddevice is installed in this environment")
def test_missing_sounddevice_gives_actionable_message():
    from modules.audio_capture import AudioUnavailable

    with pytest.raises(AudioUnavailable) as excinfo:
        list_input_devices()
    assert "sounddevice" in str(excinfo.value)


def test_transcriber_joins_segments_with_a_fake_model():
    model = FakeModel([" tell me about ", " your sql work "])
    transcriber = Transcriber(model=model)

    assert transcriber.is_loaded is True
    assert transcriber.transcribe_array(object()) == "tell me about your sql work"
    # Default is auto-detect so Filipino/Taglish is not forced into English.
    assert model.calls[0]["language"] is None
    assert model.calls[0]["task"] == "transcribe"


def test_transcriber_uses_accuracy_options_and_no_double_vad():
    model = FakeModel([" hello "])
    transcriber = Transcriber(model=model, beam_size=5)
    transcriber.transcribe_array(object(), initial_prompt="previous sentence")

    call = model.calls[0]
    assert call["beam_size"] == 5
    # The segmenter already removed silence; a second VAD would eat the start.
    assert call["vad_filter"] is False
    assert call["condition_on_previous_text"] is False
    # The bilingual hint leads; the caller's tail keeps names spelled the same.
    assert call["initial_prompt"].endswith("previous sentence")
    assert call["temperature"] == [0.0, 0.2, 0.4]


def test_device_resolution_falls_back_to_cpu_without_cuda(monkeypatch):
    import modules.transcriber as transcriber_module

    monkeypatch.setattr(transcriber_module, "cuda_available", lambda: False)
    assert transcriber_module.resolve_device("auto") == ("cpu", "int8")
    assert transcriber_module.resolve_device("cuda") == ("cpu", "int8")
    assert transcriber_module.resolve_device("cpu") == ("cpu", "int8")

    monkeypatch.setattr(transcriber_module, "cuda_available", lambda: True)
    assert transcriber_module.resolve_device("auto") == ("cuda", "float16")
    assert transcriber_module.resolve_device("cpu") == ("cpu", "int8")


def test_transcriber_file_uses_fake_model():
    transcriber = Transcriber(model=FakeModel([" hello "]))
    assert transcriber.transcribe_file("audio.wav") == "hello"


@pytest.mark.skipif(HAS_FASTER_WHISPER, reason="faster-whisper is installed here")
def test_missing_faster_whisper_gives_actionable_message():
    with pytest.raises(TranscriptionError) as excinfo:
        Transcriber(model_size="tiny.en").load()
    assert "faster-whisper" in str(excinfo.value)


def _install_fake_soundcard(monkeypatch, devices, default_speaker_name: str | None):
    import sys
    import types

    fake = types.ModuleType("soundcard")
    fake.all_microphones = lambda include_loopback=False: list(devices)

    def default_speaker():
        if default_speaker_name is None:
            raise RuntimeError("no default speaker")
        return SimpleNamespace(name=default_speaker_name)

    fake.default_speaker = default_speaker
    monkeypatch.setitem(sys.modules, "soundcard", fake)


def test_pick_loopback_index_prefers_the_default_speaker(monkeypatch):
    from modules.audio_capture import pick_loopback_index

    devices = [
        SimpleNamespace(name="Microphone (Realtek)", isloopback=False),
        SimpleNamespace(name="Speakers (Realtek)", isloopback=True),
        SimpleNamespace(name="Headset Earphone", isloopback=True),
    ]
    _install_fake_soundcard(monkeypatch, devices, "Headset Earphone")

    assert pick_loopback_index() == 2


def test_pick_loopback_index_ignores_plain_microphones(monkeypatch):
    from modules.audio_capture import pick_loopback_index

    devices = [
        SimpleNamespace(name="Microphone (Realtek)", isloopback=False),
        SimpleNamespace(name="Speakers (Realtek)", isloopback=True),
    ]
    _install_fake_soundcard(monkeypatch, devices, None)

    assert pick_loopback_index() == 1

    _install_fake_soundcard(
        monkeypatch, [SimpleNamespace(name="Microphone", isloopback=False)], None
    )
    assert pick_loopback_index() is None


def test_session_only_detects_interviewer_questions():
    session = LiveSession(detector=QuestionDetector())

    assert session.add_transcript("I worked at Acme for six years.", INTERVIEWER) is None
    assert session.add_transcript("What is your SQL experience?", CANDIDATE) is None

    detected = session.add_transcript("What is your SQL experience?", INTERVIEWER)
    assert detected is not None
    assert detected["category"] == "SQL"

    # The candidate asking a question must not create a duplicate.
    assert session.add_transcript("What is your SQL experience?", CANDIDATE) is None
    assert len(session.questions) == 1


def test_transcript_text_is_readable_and_capped():
    session = LiveSession(max_lines=3)
    for index in range(5):
        session.add_transcript(f"Statement number {index}")

    text = session.transcript_text()
    assert text.splitlines()[0] == "Interviewer: Statement number 2"
    assert len(text.splitlines()) == 3


def test_ask_delegates_to_the_engine_and_streams():
    engine = FakeEngine()
    session = LiveSession(answer_engine=engine, detector=QuestionDetector())
    tokens: list[str] = []

    answer = session.ask("Tell me about yourself", on_token=tokens.append)

    assert answer == "Suggested answer"
    assert tokens == ["Suggested ", "answer"]
    assert engine.asked == ["Tell me about yourself"]


def test_ask_without_engine_is_friendly():
    session = LiveSession()
    with pytest.raises(NoAnswerEngine) as excinfo:
        session.ask("Anything?")
    assert "Ollama" in str(excinfo.value)


def test_clear_resets_transcript_and_questions():
    session = LiveSession(answer_engine=FakeEngine())
    session.add_transcript("How do you measure data quality?")
    assert session.lines and session.questions

    session.clear()
    assert session.lines == []
    assert session.questions == []
