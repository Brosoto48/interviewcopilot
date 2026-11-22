"""
Tests for transcript stitching, complete-question holding, answer formats and
export. Pure text logic - no audio, no model, no network.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from modules.answer_engine import ANSWER_FORMATS, AnswerEngine, format_instruction
from modules.live_session import INTERVIEWER, LiveSession
from modules.streaming import (
    PaceTracker,
    SpeechSegmenter,
    backlog_seconds,
    clean_transcript_text,
    collapse_repeats,
    format_timestamp,
    merge_overlapping_text,
    word_error_rate,
)
from modules.transcript_export import export, transcript_lines

# ---------------------------------------------------------------------------
# Text stitching
# ---------------------------------------------------------------------------
def test_merge_removes_the_shared_words_once():
    merged = merge_overlapping_text(
        "so tell me about your experience with power bi dashboards",
        "power bi dashboards and sql reporting at acme",
    )
    assert merged == (
        "so tell me about your experience with power bi dashboards "
        "and sql reporting at acme"
    )
    assert merged.count("power bi") == 1


def test_merge_keeps_chronology_and_punctuation():
    assert (
        merge_overlapping_text("How do you measure,", "measure data quality?")
        == "How do you measure, data quality?"
    )


def test_collapse_repeats_removes_a_whisper_loop():
    text = "the data was clean the data was clean the data was clean"
    assert collapse_repeats(text) == "the data was clean"


def test_clean_text_only_normalises_spacing():
    assert clean_transcript_text("  so   ,  what   next ? ") == "so, what next?"
    assert clean_transcript_text("Power BI and SQL") == "Power BI and SQL"


def test_stitching_matches_a_reference_transcript_exactly():
    reference = (
        "Tell me how you measured data quality in your last role and what "
        "changed because of it"
    )
    stitched = merge_overlapping_text(
        "Tell me how you measured data quality in your last role",
        "in your last role and what changed because of it",
    )
    assert word_error_rate(reference, stitched) == 0.0


def test_word_error_rate_counts_a_missing_word():
    reference = "please describe a difficult stakeholder conversation"
    hypothesis = "please describe difficult stakeholder conversation"
    assert word_error_rate(reference, hypothesis) == pytest.approx(1 / 6)


def test_timestamps_are_readable():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(83.9) == "01:23"
    assert format_timestamp(3725) == "1:02:05"
    assert format_timestamp(None) == "--:--"


# ---------------------------------------------------------------------------
# Keeping up with playback
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_pace_tracker_reports_live_when_it_keeps_up():
    clock = FakeClock()
    pace = PaceTracker(clock=clock)
    pace.add(8.0)
    clock.now += 4.0

    assert pace.realtime_factor == pytest.approx(2.0)
    assert pace.state(0.0) == "LIVE"


def test_pace_tracker_reports_falling_behind():
    clock = FakeClock()
    pace = PaceTracker(clock=clock)
    pace.add(4.0)
    clock.now += 10.0
    assert pace.state(0.0) == "FALLING BEHIND"


def test_pace_tracker_reports_processing_for_a_small_backlog():
    clock = FakeClock()
    pace = PaceTracker(clock=clock)
    pace.add(5.0)
    clock.now += 5.0
    assert pace.state(10.0) == "PROCESSING"
    assert backlog_seconds(3, 8.0) == 24.0


# ---------------------------------------------------------------------------
# Complete questions only
# ---------------------------------------------------------------------------
def test_a_question_cut_in_half_is_held_until_it_is_complete():
    session = LiveSession()

    assert session.add_transcript("How do you", INTERVIEWER) is None
    assert session.pending_question == "How do you"
    assert session.questions == []

    detected = session.add_transcript(
        "measure data quality in your last role?", INTERVIEWER
    )
    assert detected is not None
    assert detected["question"] == "How do you measure data quality in your last role?"
    assert len(session.questions) == 1


def test_partial_text_is_never_stored_or_analysed():
    session = LiveSession()
    assert session.add_transcript("What is your", INTERVIEWER, final=False) is None
    assert session.lines == []
    assert session.pending_question == ""


def test_a_completed_question_produces_one_answer():
    session = LiveSession()
    detected = session.add_transcript("What is your experience with SQL?", INTERVIEWER)
    assert detected is not None and detected["category"] == "SQL"


def test_your_own_voice_never_creates_a_question():
    session = LiveSession()
    assert session.add_transcript("What is your SQL experience?", "candidate") is None
    assert session.questions == []


# ---------------------------------------------------------------------------
# Answer formatting
# ---------------------------------------------------------------------------
class _Client:
    def chat(self, messages, **_kwargs):
        return "answer"


RESUME = "Data Analyst at Acme. Built SQL views and Power BI dashboards."


@pytest.mark.parametrize("style", sorted(ANSWER_FORMATS))
def test_the_selected_format_reaches_the_prompt(style):
    engine = AnswerEngine(_Client(), RESUME, "", answer_format=style)
    joined = "\n".join(
        message["content"] for message in engine.build_messages("Tell me about a deadline")
    )

    assert f"OUTPUT FORMAT ({style})" in joined
    assert ANSWER_FORMATS[style]["instruction"] in joined
    assert "RESUME EXCERPTS" in joined  # grounding rules survive every format


def test_smart_adaptive_is_the_default_format():
    engine = AnswerEngine(_Client(), RESUME, "")
    assert engine.answer_format == "adaptive"
    assert "star" in format_instruction(None).lower()
    assert AnswerEngine(_Client(), RESUME, "", answer_format="paragraph").answer_format == (
        "paragraph"
    )


def test_star_and_bullets_are_different_instructions():
    star, bullets = format_instruction("star"), format_instruction("bullets")
    assert "Situation:" in star and "Result:" in star
    assert "- " in bullets
    assert star != bullets


def test_an_unknown_format_falls_back_to_the_default():
    engine = AnswerEngine(_Client(), RESUME, "", answer_format="haiku")
    assert engine.answer_format == "adaptive"
    assert engine.set_format("bullet") == "adaptive"
    assert engine.set_format("concise") == "concise"


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def test_transcript_can_be_exported_as_txt_and_docx(tmp_path):
    session = LiveSession()
    session.add_transcript("Tell me about your SQL work.", INTERVIEWER, start=12.0)
    session.add_transcript("I built views for reporting.", "candidate", start=18.0)

    lines = transcript_lines(session)
    assert lines == ["[00:12] Interviewer: Tell me about your SQL work."]
    # The candidate's own answer is never exported, in any format.
    assert not any("I built views" in line for line in lines)

    text = export(tmp_path / "transcript.txt", session, title="Mock").read_text("utf-8")
    assert "Mock" in text and "[00:12] Interviewer: Tell me about your SQL work." in text
    assert "I built views for reporting." not in text

    from docx import Document

    document = Document(str(export(tmp_path / "t.docx", session, title="Mock")))
    body = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "I built views for reporting." not in body
    assert "Tell me about your SQL work." in body
