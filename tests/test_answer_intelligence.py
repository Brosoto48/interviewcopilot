"""Answers combine real experience with professional knowledge - without inventing it."""

from modules.answer_engine import SYSTEM_PROMPT, AnswerEngine
from modules.answer_formats import ANSWER_FORMATS, num_predict_for
from modules.grounding import SUPPLEMENTARY_BACKGROUND, sanitize_answer

RESUME = """JOHN CANDIDATE
Data Analyst

SUMMARY
Data analyst with experience in master data and reporting.

EXPERIENCE
Data Analyst, Willis Towers Watson (2024-2025)
- Validated and reconciled supplier and buyer master data.
- Built Excel reports with XLOOKUP and PivotTables.

SKILLS
Excel, XLOOKUP, PivotTables, Power Query, basic SQL, Tableau
"""

JOB = """Data Analyst
The role requires data validation, master data management and reporting."""


class FakeClient:
    def chat(self, messages, **kwargs):  # noqa: ANN001, ANN003
        return "A grounded answer."


def _text(engine: AnswerEngine, question: str) -> str:
    return "\n".join(message["content"] for message in engine.build_messages(question))


def _prompt_text(question: str = "How do you ensure data accuracy?") -> str:
    return _text(AnswerEngine(FakeClient(), RESUME, JOB), question)


# ---------------------------------------------------------------------------
# What the model is allowed to say
# ---------------------------------------------------------------------------
def test_prompt_separates_experience_understanding_and_intent():
    lowered = SYSTEM_PROMPT.lower()

    assert "what i did" in lowered
    assert "what i understand" in lowered
    assert "what i would do" in lowered
    # Professional knowledge is allowed ...
    assert "general professional knowledge" in lowered
    # ... but it may never become a claimed experience.
    assert "never present general knowledge as my own experience" in lowered
    assert "never invent" in lowered


def test_prompt_still_forbids_coaching():
    lowered = SYSTEM_PROMPT.lower()

    assert "your resume doesn't show this" in lowered
    assert "think about a time when" in lowered
    assert "first person" in lowered


def test_prompt_names_the_concepts_a_strong_answer_can_explain():
    lowered = SYSTEM_PROMPT.lower()

    assert "data quality dimensions" in lowered
    assert "data governance" in lowered
    assert "power bi" in lowered


def test_prompt_asks_for_an_honest_answer_about_unused_tools():
    lowered = SYSTEM_PROMPT.lower()

    assert "not used it at work yet" in lowered
    assert "transfer" in lowered


# ---------------------------------------------------------------------------
# Context: resume first, supplementary background second
# ---------------------------------------------------------------------------
def test_supplementary_background_is_sent_and_marked_as_secondary():
    text = _prompt_text()

    assert "ADDITIONAL BACKGROUND" in text
    assert "Moscord" in text
    assert "overrides anything that differs" in text
    assert SUPPLEMENTARY_BACKGROUND in text
    # The resume is still there and still comes first.
    assert text.index("CANDIDATE PROFILE") < text.index("ADDITIONAL BACKGROUND")


def test_general_question_still_gets_real_evidence():
    text = _prompt_text("How do you ensure data accuracy?")

    assert "RESUME EXCERPTS" in text
    assert "validation rules" in text.lower() or "validated" in text.lower()


def test_power_bi_question_gets_the_honesty_rules():
    text = _prompt_text("Do you have experience with Power BI?")

    assert "Power BI" in text
    assert "interview question" in text.lower()


# ---------------------------------------------------------------------------
# The sanitizer keeps honest sentences
# ---------------------------------------------------------------------------
def test_honest_transferable_answer_survives_sanitising():
    answer = (
        "I haven't used Power BI professionally yet. "
        "My Excel and Power Query work gave me a solid foundation for building "
        "reports from cleaned data. "
        "I would pick up Power BI quickly and I'm keen to learn it."
    )

    cleaned, dropped = sanitize_answer(answer)

    assert dropped == []
    assert cleaned == answer


def test_concept_explanation_survives_sanitising():
    answer = (
        "Data governance is the set of rules that decide who owns a data set, who "
        "can change it and how it is kept accurate. "
        "In my master data work I applied that by checking supplier and buyer "
        "records against the source before they were published."
    )

    cleaned, dropped = sanitize_answer(answer)

    assert dropped == []
    assert "Data governance is the set of rules" in cleaned


# ---------------------------------------------------------------------------
# Answer shape: concepts may be explained, tools may not be claimed
# ---------------------------------------------------------------------------
def test_technical_format_allows_a_concept_explanation():
    instruction = ANSWER_FORMATS["technical"]["instruction"]

    assert "what the tool, process or concept is" in instruction
    assert "only when the excerpts mention it" in instruction


def test_star_can_fall_back_to_an_honest_approach():
    instruction = ANSWER_FORMATS["star"]["instruction"].lower()

    assert "have not faced that exact" in instruction
    assert "as an approach" in instruction


# ---------------------------------------------------------------------------
# Response speed budget
# ---------------------------------------------------------------------------
def test_length_budgets_are_unchanged():
    assert num_predict_for("short") == 120
    assert num_predict_for("medium") == 200
    assert num_predict_for("long") == 380


def test_system_prompt_stays_small():
    # Every extra prompt token costs real seconds on a local 3B model.
    assert len(SYSTEM_PROMPT) < 3600
