"""Resume grounding: no coaching sentences, no invented facts, real profile.

These tests mirror the acceptance criteria from the product request: the
"Tell me about yourself" answer must be built from the resume, behavioural
questions must not produce "Think about a time ..." coaching, and a technical
question must find the Excel facts.
"""

from __future__ import annotations

import pytest

from modules.answer_engine import SYSTEM_PROMPT, AnswerEngine
from modules.grounding import (
    AnswerStreamFilter,
    build_profile_brief,
    has_banned_phrases,
    honest_fallback,
    is_banned_sentence,
    sanitize_answer,
)

RESUME = """Juan Dela Cruz
Information Systems graduate specializing in Business Analytics

EDUCATION
BS Information Systems, Major in Business Analytics - University of Santo Tomas (2019)

WORK EXPERIENCE
Data Analyst - Willis Towers Watson (2022 - 2024)
- Validated and reconciled operational data, investigated discrepancies and prepared quality reports.
- Cleaned and standardized master data for supplier and buyer records.
Data Processing Associate - Moscord (2020 - 2022)
- Processed purchase orders and maintained supplier data quality.
- Used Excel XLOOKUP, PivotTables and Power Query for mapping and cleansing.

SKILLS
Advanced Excel (XLOOKUP, PivotTables, Power Query), basic SQL, Tableau, data validation, master data management
"""

JOB = """Data Analyst
Requirements
- Advanced Excel and SQL for reporting
- Experience with data quality, reconciliation and master data
"""

BAD_ANSWER = (
    "Your resume doesn't show this - answer from your own experience. "
    "Think about a time when you had to overcome a challenge at work. "
    "I'm an Information Systems graduate with experience in data validation, "
    "reconciliation and master data management at Willis Towers Watson."
)


class FakeClient:
    def __init__(self, reply: str = "A grounded answer."):
        self.reply = reply
        self.messages: list[dict] = []

    def chat(self, messages, temperature=0.4, num_ctx=4096, on_token=None, stop_event=None):
        self.messages = list(messages)
        if on_token is not None:
            on_token(self.reply)
        return self.reply


# ---------------------------------------------------------------------------
# Profile brief
# ---------------------------------------------------------------------------
def test_profile_brief_keeps_the_real_sections():
    brief = build_profile_brief(RESUME)

    assert "EDUCATION:" in brief
    assert "EXPERIENCE:" in brief
    assert "SKILLS:" in brief
    assert "Business Analytics" in brief
    assert "Willis Towers Watson" in brief
    assert "Power Query" in brief


def test_profile_brief_is_empty_without_a_resume():
    assert build_profile_brief("") == ""


def test_profile_brief_handles_an_unstructured_resume():
    brief = build_profile_brief("Data processing and validation for three years.")
    assert "data processing" in brief.lower()


# ---------------------------------------------------------------------------
# Banned sentences
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "sentence",
    [
        "Your resume doesn't show this.",
        "Your resume does not mention any project management work.",
        "Answer from your own experience.",
        "Think about a time when you solved a problem.",
        "Consider a project where you collaborated with others.",
        "You should mention your Excel skills.",
        "Be sure to include a metric here.",
        "In your answer, describe the situation first.",
        "This is a good opportunity to talk about leadership.",
        "Remember to keep it short.",
    ],
)
def test_coaching_sentences_are_recognised(sentence):
    assert is_banned_sentence(sentence) is True


def test_a_real_answer_sentence_is_not_banned():
    assert is_banned_sentence(
        "I validated supplier data and reconciled discrepancies before month end."
    ) is False


def test_sanitizing_removes_only_the_coaching():
    clean, dropped = sanitize_answer(BAD_ANSWER)

    assert len(dropped) == 2
    assert "doesn't show" not in clean
    assert "Think about a time" not in clean
    assert "Information Systems graduate" in clean
    assert "master data management" in clean


def test_bullets_survive_sanitizing():
    text = "- I reconciled supplier records.\n- Think about a time you did this."
    clean, _dropped = sanitize_answer(text)

    assert clean.strip() == "- I reconciled supplier records."


def test_has_banned_phrases_is_false_for_good_text():
    assert has_banned_phrases("I cleaned master data and validated purchase orders.") is False


def test_fallback_stays_in_the_first_person():
    line = honest_fallback("SKILLS: Excel, SQL, data validation")
    assert "I'd" in line
    assert "Excel" in line
    assert not has_banned_phrases(line)


# ---------------------------------------------------------------------------
# Streaming gate
# ---------------------------------------------------------------------------
def test_streaming_gate_passes_normal_text_immediately():
    emitted: list[str] = []
    gate = AnswerStreamFilter(emit=emitted.append)

    for token in ("I ", "validated ", "supplier ", "records."):
        gate.feed(token)

    assert "".join(emitted) == "I validated supplier records."


def test_streaming_gate_never_emits_coaching_text():
    emitted: list[str] = []
    gate = AnswerStreamFilter(emit=emitted.append)

    for token in (
        "I reconciled the ", "supplier data. ",
        "Your resume ", "doesn't show ", "this. ",
        "Think about ", "a time when ", "you did this. ",
        "I also ", "used Excel daily.",
    ):
        gate.feed(token)
    gate.flush()

    shown = "".join(emitted)
    assert "doesn't show" not in shown
    assert "Think about" not in shown
    assert "I reconciled the supplier data." in shown
    assert "used Excel daily" in shown


# ---------------------------------------------------------------------------
# Prompt and context
# ---------------------------------------------------------------------------
def test_system_prompt_forbids_coaching_and_inventing():
    lowered = SYSTEM_PROMPT.lower()

    assert "never invent" in lowered
    assert "think about a time" in lowered  # named as forbidden
    assert "your resume doesn't show this" in lowered
    assert "first person" in lowered
    assert "taglish" in lowered


def test_prompt_contains_the_profile_for_tell_me_about_yourself():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    text = "\n".join(message["content"] for message in engine.build_messages("Tell me about yourself."))

    assert "CANDIDATE PROFILE" in text
    assert "Willis Towers Watson" in text
    assert "Business Analytics" in text
    assert "RESUME EXCERPTS" in text


def test_broad_question_still_has_resume_context():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    # Every word here is a stopword for the search: the overview must fill in.
    sources = engine.sources("Tell me about yourself")
    assert sources
    assert any(chunk.source == "resume" for chunk in sources)


def test_technical_question_retrieves_the_excel_facts():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    text = "\n".join(message["content"] for message in engine.build_messages("How proficient are you in Excel?"))

    assert "XLOOKUP" in text or "PivotTables" in text
    assert "RESUME EXCERPTS" in text


def test_behavioural_question_uses_documented_discrepancy_work():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    text = "\n".join(
        message["content"]
        for message in engine.build_messages("Tell me about a time you handled a data discrepancy.")
    )

    assert "discrepanc" in text.lower() or "reconcil" in text.lower()


def test_generated_answer_is_sanitized_end_to_end():
    client = FakeClient(BAD_ANSWER)
    engine = AnswerEngine(client, RESUME, JOB)

    answer = engine.suggest("Tell me about yourself.")

    assert not has_banned_phrases(answer)
    assert "Information Systems graduate" in answer
    # The stored history is the clean answer, so follow-ups stay clean too.
    assert engine.history[-1][1] == answer


def test_no_coaching_is_sent_to_the_model_either():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    question = engine.build_messages("Tell me about yourself.")[-1]["content"]

    assert "say so explicitly" not in question.lower()
    assert "closest documented experience" in question.lower()
