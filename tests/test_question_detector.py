"""Tests for live question detection (pure text logic)."""

from __future__ import annotations

from modules.question_detector import (
    QuestionDetector,
    classify_question,
    is_question,
    normalize_question,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_is_question_recognises_interview_forms():
    assert is_question("What does good master data management look like?")
    assert is_question("Tell me about yourself.")
    assert is_question("Walk me through your last role")
    assert is_question("Can you explain how you validate data")
    assert is_question("Describe a difficult stakeholder")

    assert not is_question("I worked at Acme for six years.")
    assert not is_question("Our team used SQL every day.")
    assert not is_question("okay")


def test_normalize_question_strips_filler_and_punctuation():
    assert normalize_question("So, what is SQL?") == "what is sql"
    assert normalize_question("  Um, tell me about yourself. ") == "tell me about yourself"


def test_classify_question():
    assert classify_question("What are your salary expectations?") == "Salary Expectations"
    assert classify_question("How would you debug a slow SQL query?") == "SQL"
    assert classify_question("Tell me about yourself") == "Introduction"
    assert classify_question("Tell me about a time you disagreed with a manager") == "Behavioral"
    assert classify_question("What would you do if the data looked wrong?") == "Situational"


def test_detector_ignores_the_candidate():
    detector = QuestionDetector()
    assert detector.feed("What is your experience with SQL?", speaker="candidate") is None


def test_detector_returns_question_and_category():
    detector = QuestionDetector()
    result = detector.feed("How do you measure data quality?")
    assert result is not None
    assert result["question"] == "How do you measure data quality?"
    assert result["category"] == "Data Quality"


def test_detector_dedupes_fragments_and_repeats():
    clock = FakeClock()
    detector = QuestionDetector(cooldown_seconds=8, clock=clock)

    assert detector.feed("How do you") is None  # too short
    assert detector.feed("How do you measure data quality") is not None
    assert detector.feed("how do you measure data quality?") is None  # same question
    assert detector.feed("How do you measure data quality across the ERP") is None  # growing fragment

    clock.advance(9)
    assert detector.feed("How do you measure data quality across the ERP") is not None


def test_detector_allows_different_questions_back_to_back():
    clock = FakeClock()
    detector = QuestionDetector(cooldown_seconds=8, clock=clock)

    assert detector.feed("What is your experience with SQL?") is not None
    assert detector.feed("Tell me about a time you missed a deadline.") is not None


def test_reset_allows_asking_the_same_question_again():
    detector = QuestionDetector(clock=FakeClock())
    first = detector.feed("Why do you want this role?")
    assert first is not None
    assert detector.feed("Why do you want this role?") is None

    detector.reset()
    assert detector.feed("Why do you want this role?") is not None
