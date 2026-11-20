"""Tests for grounded answer generation (fake model client, no Ollama)."""

from __future__ import annotations

import pytest

from modules.answer_engine import SYSTEM_PROMPT, AnswerEngine

RESUME = """Data Analyst - Acme Manufacturing (2019 - 2024)
- Built SQL views and Power BI dashboards for weekly sales reporting.
- Cleaned duplicate vendor records and introduced validation rules.
Skills: Excel, SQL, Power BI.
"""

JOB = """Master Data Analyst
Requirements
- Strong SQL and Excel skills.
- Experience with data quality and validation rules.
"""


class FakeClient:
    def __init__(self, reply: str = "A grounded answer."):
        self.reply = reply
        self.calls: list[dict] = []

    def chat(self, messages, temperature=0.4, num_ctx=4096, on_token=None, stop_event=None):
        self.calls.append(
            {"messages": messages, "temperature": temperature, "num_ctx": num_ctx}
        )
        if on_token is not None:
            for piece in ("A grounded ", "answer."):
                on_token(piece)
        return self.reply


def test_prompt_contains_grounding_rules_and_excerpts():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    messages = engine.build_messages("How do you handle data quality?")

    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "never invent" in messages[0]["content"].lower()
    assert "RESUME EXCERPTS" in messages[1]["content"]
    assert "validation rules" in messages[1]["content"]
    assert "JOB DESCRIPTION EXCERPTS" in messages[1]["content"]
    assert "Interview question" in messages[-1]["content"]
    assert messages[-1]["role"] == "user"


def test_prompt_marks_missing_resume_evidence():
    engine = AnswerEngine(FakeClient(), "", JOB)
    messages = engine.build_messages("Tell me about your Kubernetes experience")
    assert "(none matched this question)" in messages[1]["content"]


def test_suggest_returns_text_streams_tokens_and_records_history():
    client = FakeClient("Use the Acme example.")
    engine = AnswerEngine(client, RESUME, JOB, temperature=0.2, num_ctx=3072)
    tokens: list[str] = []

    answer = engine.suggest("How do you approach reporting?", on_token=tokens.append)

    assert answer == "Use the Acme example."
    assert tokens == ["A grounded ", "answer."]
    assert client.calls[0]["temperature"] == 0.2
    assert client.calls[0]["num_ctx"] == 3072
    assert engine.history == [("How do you approach reporting?", "Use the Acme example.")]


def test_history_is_limited_and_included_in_prompts():
    client = FakeClient()
    engine = AnswerEngine(client, RESUME, JOB, history_limit=2)
    engine.suggest("First question")
    engine.suggest("Second question")
    engine.suggest("Third question")

    assert len(engine.history) == 2
    messages = engine.build_messages("Fourth question")
    roles = [message["role"] for message in messages]
    assert roles.count("assistant") == 2
    assert "Second question" in " ".join(message["content"] for message in messages)


def test_empty_question_is_rejected():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    with pytest.raises(ValueError):
        engine.suggest("   ")


def test_sources_come_from_the_right_document():
    engine = AnswerEngine(FakeClient(), RESUME, JOB)
    sources = engine.sources("duplicate vendor validation rules")

    assert sources
    assert any(source.source == "resume" for source in sources)


def test_context_can_be_rebuilt_after_switching_resume():
    engine = AnswerEngine(FakeClient(), "", "")
    assert engine.retriever.is_empty()

    count = engine.set_context(RESUME, JOB)
    assert count > 0
    assert not engine.retriever.is_empty()
