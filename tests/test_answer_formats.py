"""
Tests for the answer formats and the independent answer length.

Pure prompt logic: the fake client records exactly what the model would see.
"""

from __future__ import annotations

import pytest

from modules.answer_engine import (
    ANSWER_FORMAT_ORDER,
    ANSWER_FORMATS,
    ANSWER_LENGTH_ORDER,
    ANSWER_LENGTHS,
    DEFAULT_ANSWER_FORMAT,
    AnswerEngine,
    format_instruction,
    length_instruction,
)

RESUME = """Data Analyst - Acme Manufacturing (2019 - 2024)
- Built SQL views and Power BI dashboards for weekly sales reporting.
- Cleaned duplicate vendor records and introduced validation rules.
Skills: Excel, SQL, Power BI.
"""

JOB = "Master Data Analyst\n- Strong SQL and Excel skills.\n- Experience with data quality."


class Client:
    def __init__(self):
        self.messages: list[dict[str, str]] = []
        self.options: dict = {}

    def chat(self, messages, temperature=0.4, num_ctx=4096, on_token=None, stop_event=None, **options):
        self.messages = list(messages)
        self.options = options
        if on_token is not None:
            on_token("ok")
        return "ok"


class CappedClient(Client):
    """A client that understands the optional speed/cost arguments."""

    def chat(
        self,
        messages,
        temperature=0.4,
        num_ctx=4096,
        on_token=None,
        stop_event=None,
        num_predict=None,
        keep_alive=None,
    ):
        self.calls = {"num_predict": num_predict, "keep_alive": keep_alive}
        return super().chat(messages, temperature, num_ctx, on_token, stop_event)


def prompt(engine: AnswerEngine, question: str = "Tell me about a deadline") -> str:
    return "\n".join(message["content"] for message in engine.build_messages(question))


def test_every_requested_format_exists_with_a_label():
    for key in ("adaptive", "bullets", "detailed", "conversational", "star", "quick", "technical"):
        assert key in ANSWER_FORMATS
        assert ANSWER_FORMATS[key]["label"]
        assert ANSWER_FORMATS[key]["instruction"]
    assert set(ANSWER_FORMAT_ORDER) <= set(ANSWER_FORMATS)
    assert len(ANSWER_FORMAT_ORDER) == 8


def test_smart_adaptive_is_the_default_and_explains_its_rules():
    engine = AnswerEngine(Client(), RESUME, JOB)
    assert engine.answer_format == DEFAULT_ANSWER_FORMAT == "adaptive"
    instruction = format_instruction(None)
    assert "STAR" in instruction
    assert "technical" in instruction.lower()


@pytest.mark.parametrize("style", ANSWER_FORMAT_ORDER)
def test_each_format_reaches_the_prompt(style):
    engine = AnswerEngine(Client(), RESUME, JOB, answer_format=style)
    text = prompt(engine)

    assert f"OUTPUT FORMAT ({style})" in text
    assert ANSWER_FORMATS[style]["instruction"] in text
    assert "RESUME EXCERPTS" in text  # grounding survives every format


@pytest.mark.parametrize("length", ANSWER_LENGTH_ORDER)
def test_each_length_reaches_the_prompt(length):
    engine = AnswerEngine(Client(), RESUME, JOB, answer_length=length)
    text = prompt(engine)

    assert f"ANSWER LENGTH ({length})" in text
    assert str(ANSWER_LENGTHS[length]["instruction"]) in text


@pytest.mark.parametrize("style", ["bullets", "conversational", "star", "technical"])
@pytest.mark.parametrize("length", ["short", "long"])
def test_format_and_length_are_independent(style, length):
    engine = AnswerEngine(Client(), RESUME, JOB, answer_format=style, answer_length=length)
    text = prompt(engine)

    assert f"OUTPUT FORMAT ({style})" in text
    assert f"ANSWER LENGTH ({length})" in text


def test_bullets_ask_for_the_most_important_point_first():
    engine = AnswerEngine(Client(), RESUME, JOB, answer_format="bullets")
    assert "most important point first" in prompt(engine)


def test_star_keeps_all_four_labels():
    instruction = ANSWER_FORMATS["star"]["instruction"]
    for label in ("Situation:", "Task:", "Action:", "Result:"):
        assert label in instruction


def test_quick_answers_must_still_be_useful():
    instruction = ANSWER_FORMATS["quick"]["instruction"]
    assert "never" in instruction.lower()
    assert "yes" in instruction.lower()


def test_technical_answers_may_not_invent_tools():
    instruction = ANSWER_FORMATS["technical"]["instruction"]
    assert "only when the excerpts mention it" in instruction


def test_conversational_asks_for_speech_not_documentation():
    instruction = ANSWER_FORMATS["conversational"]["instruction"].lower()
    assert "contractions" in instruction or "talks" in instruction


def test_length_caps_the_tokens_the_model_may_generate():
    engine = AnswerEngine(Client(), RESUME, JOB, answer_length="short")
    assert engine.num_predict == ANSWER_LENGTHS["short"]["num_predict"]

    short, medium, long = (
        AnswerEngine(Client(), RESUME, JOB, answer_length=name).num_predict
        for name in ("short", "medium", "long")
    )
    assert short < medium < long


def test_the_speed_options_are_only_sent_to_a_client_that_accepts_them():
    plain = Client()
    AnswerEngine(plain, RESUME, JOB, answer_length="short").suggest("What is SQL?")
    assert plain.options == {}  # an older client is not asked for unknown arguments

    capped = CappedClient()
    AnswerEngine(capped, RESUME, JOB, answer_length="short").suggest("What is SQL?")
    assert capped.calls["num_predict"] == ANSWER_LENGTHS["short"]["num_predict"]
    assert capped.calls["keep_alive"] == "30m"


def test_unknown_values_fall_back_instead_of_crashing():
    engine = AnswerEngine(Client(), RESUME, JOB, answer_format="sonnet", answer_length="epic")
    assert engine.answer_format == "adaptive"
    assert engine.answer_length == "medium"
    assert engine.set_format("technical") == "technical"
    assert engine.set_length("long") == "long"
    assert engine.set_length(None) == "medium"


def test_a_stored_legacy_format_still_works():
    engine = AnswerEngine(Client(), RESUME, JOB, answer_format="concise")
    assert engine.answer_format == "concise"
    assert "OUTPUT FORMAT (concise)" in prompt(engine)


def test_the_prompt_tells_the_model_to_sound_spoken():
    engine = AnswerEngine(Client(), RESUME, JOB)
    text = prompt(engine).lower()
    assert "first person" in text
    assert "spoken" in text
    assert length_instruction("short").startswith("ANSWER LENGTH (short)")
