"""English / Filipino / Taglish recognition settings (no audio, no model download)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from modules.streaming import clean_transcript_text
from modules.transcriber import (
    DEFAULT_HOTWORDS,
    Transcriber,
    extract_hotwords,
    is_english_only_model,
    resolve_language,
    resolve_model_for_language,
)

TAGLISH = (
    "Can you explain kung paano mo hinahandle yung data discrepancies?"
)
FILIPINO = (
    "Okay naman yung experience ko sa previous company, pero marami rin akong "
    "natutunan sa data validation."
)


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
            language=options.get("language") or "tl",
            language_probability=0.9,
            duration=0.0,
            duration_after_vad=0.0,
        )


# ---------------------------------------------------------------------------
# Language resolution
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["auto", "AUTO", "", None, "detect", "automatic"])
def test_auto_detect_is_the_safe_default(value):
    assert resolve_language(value) is None


@pytest.mark.parametrize("value", ["en", "English", "ENG"])
def test_english_values(value):
    assert resolve_language(value) == "en"


@pytest.mark.parametrize("value", ["tl", "fil", "Filipino", "Tagalog", "TAGALOG"])
def test_filipino_values(value):
    assert resolve_language(value) == "tl"


def test_an_unknown_value_never_forces_english():
    # Silently forcing English is what produced English guesses for Tagalog.
    assert resolve_language("klingon-ish") is None


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
def test_english_only_models_are_recognised():
    assert is_english_only_model("small.en") is True
    assert is_english_only_model("base.en") is True
    assert is_english_only_model("small") is False
    assert is_english_only_model("large-v3") is False


def test_auto_detect_never_uses_an_english_only_model():
    model, note = resolve_model_for_language("small.en", None)

    assert model == "small"
    assert "multilingual" in note.lower()


def test_filipino_never_uses_an_english_only_model():
    model, note = resolve_model_for_language("base.en", "tl")

    assert model == "base"
    assert note


def test_english_only_is_kept_when_english_was_chosen():
    model, note = resolve_model_for_language("small.en", "en")

    assert model == "small.en"
    assert note == ""


def test_multilingual_model_is_never_downgraded():
    assert resolve_model_for_language("medium", None) == ("medium", "")
    assert resolve_model_for_language("large-v3", "tl") == ("large-v3", "")


# ---------------------------------------------------------------------------
# Decoding options
# ---------------------------------------------------------------------------
def test_auto_detect_leaves_the_language_to_whisper():
    model = FakeModel(["Okay naman yung experience ko."])
    transcriber = Transcriber(model=model, language="auto")

    transcriber.transcribe_array(object())

    call = model.calls[0]
    assert call["language"] is None
    # Transcription, never translation: Filipino words must survive.
    assert call["task"] == "transcribe"
    assert call["beam_size"] >= 1
    assert call["condition_on_previous_text"] is False


def test_filipino_setting_uses_the_tagalog_code():
    model = FakeModel(["Salamat po."])
    transcriber = Transcriber(model=model, language="filipino")

    transcriber.transcribe_array(object())

    assert model.calls[0]["language"] == "tl"
    assert transcriber.language_label == "Filipino/Tagalog"


def test_english_setting_is_still_available():
    model = FakeModel(["Thank you."])
    transcriber = Transcriber(model=model, language="english")

    transcriber.transcribe_array(object())

    assert model.calls[0]["language"] == "en"


def test_prompt_hint_keeps_taglish_spelling_stable():
    model = FakeModel(["hello"])
    transcriber = Transcriber(model=model, language="auto")

    transcriber.transcribe_array(object(), initial_prompt="previous sentence")

    prompt = model.calls[0]["initial_prompt"]
    assert "Filipino" in prompt
    assert prompt.endswith("previous sentence")


def test_hotwords_are_passed_when_supported():
    model = FakeModel(["hello"])
    transcriber = Transcriber(model=model, language="auto", hotwords=["XLOOKUP", "Power Query"])

    transcriber.transcribe_array(object())

    hotwords = model.calls[0]["hotwords"]
    assert "XLOOKUP" in hotwords
    assert "Power Query" in hotwords


def test_default_glossary_covers_interview_terms():
    assert "data validation" in DEFAULT_HOTWORDS
    assert "reconciliation" in DEFAULT_HOTWORDS
    assert "Excel" in DEFAULT_HOTWORDS


def test_resume_vocabulary_becomes_hotwords():
    words = extract_hotwords(
        "Data Analyst at Willis Towers Watson. Skills: XLOOKUP, PivotTables, "
        "Power Query, Tableau, SQL."
    )
    lowered = [word.lower() for word in words]

    assert "xlookup" in lowered
    assert "tableau" in lowered
    assert "sql" in lowered
    assert "data validation" in lowered  # the built-in glossary is always included


# ---------------------------------------------------------------------------
# Text is preserved, not translated
# ---------------------------------------------------------------------------
def test_taglish_transcript_keeps_both_languages():
    cleaned = clean_transcript_text(TAGLISH)
    assert "Can you explain" in cleaned
    assert "kung paano mo hinahandle" in cleaned
    assert "data discrepancies" in cleaned


def test_filipino_transcript_keeps_the_filipino_words():
    cleaned = clean_transcript_text(FILIPINO)
    assert "Okay naman yung experience ko" in cleaned
    assert "natutunan sa data validation" in cleaned


def test_transcribe_window_uses_the_configured_mode():
    model = FakeModel(["Can you explain kung paano mo hinahandle yung discrepancies?"])
    transcriber = Transcriber(model=model, language="auto")
    window = SimpleNamespace(samples=object(), start=1.0, end=4.0)

    chunk = transcriber.transcribe_window(window, initial_prompt="tail")

    assert "kung paano" in chunk.text
    assert model.calls[0]["language"] is None
    assert chunk.language == "tl"
