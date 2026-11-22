"""
Answer formats and answer lengths (pure data, no model involved).

The Live page offers two independent choices:

* ``ANSWER_FORMATS`` - the shape of the answer. "adaptive" lets the model pick
  the shape that fits the question; the rest force a specific one.
* ``ANSWER_LENGTHS`` - how long it may be. The length also caps the number of
  tokens the model may generate (``num_predict``), which is what makes a short
  answer fast instead of merely short after the fact.

Both are sent to the model as their own system messages, so the honesty rules in
``modules.answer_engine.SYSTEM_PROMPT`` still apply to every combination.

The text lives here - not in the engine - so the prompt wording can be reviewed
on its own and the Live page can list the choices without importing the model.
"""

from __future__ import annotations

# The formats offered on the Live interview page, keyed by the value stored in
# the settings table. The order shown to the user is ANSWER_FORMAT_ORDER.
ANSWER_FORMATS: dict[str, dict[str, str]] = {
    "adaptive": {
        "label": "Smart Adaptive (picks the best shape)",
        "instruction": (
            "Pick the shape that fits this question and use it: 'tell me about yourself' "
            "-> a spoken introduction (education, relevant experience, skills, one "
            "supported achievement, then fit) of roughly 30-60 seconds; a behavioural or "
            "experience question -> STAR (Situation, Task, Action, Result); a simple or "
            "factual question -> two or three conversational sentences; a technical or "
            "concept question -> a short structured explanation (what it is and why it "
            "matters, how it connects to your real tools and data work, and how you would "
            "apply it here). Plain text, no headings."
        ),
    },
    "paragraph": {
        "label": "Sentence / paragraph",
        "instruction": (
            "Answer as flowing spoken sentences, roughly 80-130 words (20-40 seconds). "
            "Plain prose: no bullet symbols, no headings, no emoji, nothing that cannot "
            "be read aloud naturally."
        ),
    },
    "bullets": {
        "label": "Bullet points",
        "instruction": (
            "Answer as 3-5 short bullet points, each one line, written so each point can "
            "be said out loud. Put the most important point first. Start every line with "
            "'- '. No headings, no emoji, and no more than 90 words in total."
        ),
    },
    "conversational": {
        "label": "Natural conversation",
        "instruction": (
            "Answer the way a confident person talks in an interview: contractions, short "
            "sentences, everyday words, no lists, no headings, no buzzwords. 60-120 words."
        ),
    },
    "detailed": {
        "label": "Detailed answer",
        "instruction": (
            "Answer thoroughly in 160-230 words: the direct answer, two or three concrete "
            "examples from the excerpts (or the closest documented experience plus the "
            "relevant professional practice), and the result of each. Use short "
            "paragraphs; no markdown headings, no emoji."
        ),
    },
    "star": {
        "label": "STAR method (behavioural)",
        "instruction": (
            "Answer in four labelled parts, each on its own line and starting with the "
            "label: 'Situation:', 'Task:', 'Action:', 'Result:'. Keep each part to 1-3 "
            "sentences; every personal detail must come from the excerpts. If there is "
            "no specific example, say briefly that you have not faced that exact "
            "situation yet, then use the same four parts to describe how you would "
            "handle it - as an approach, with no invented events or results."
        ),
    },
    "quick": {
        "label": "Quick answer",
        "instruction": (
            "Answer in one or two sentences, at most 35 words: the direct answer first, "
            "then at most one supporting detail. No lists, no headings. Even short, it must "
            "answer the question - never reply with only 'yes', 'no' or a fragment."
        ),
    },
    "technical": {
        "label": "Technical answer",
        "instruction": (
            "Answer as a structured technical explanation in three short paragraphs and no "
            "headings: what the tool, process or concept is and why it matters, accurately "
            "and in general terms; how the candidate actually used it, or which closely "
            "related tools they used instead, according to the excerpts; and how that "
            "connects to this role. 80-150 words. Name a technology as something the "
            "candidate has used only when the excerpts mention it."
        ),
    },
    # Kept so a value stored by an older version keeps working.
    "concise": {
        "label": "Short / concise summary (legacy)",
        "instruction": (
            "Answer in at most three sentences and 45 words: the single strongest point "
            "first, then one supporting detail. No bullet points, no headings."
        ),
    },
}

# What the selector shows, in order. "concise" is intentionally hidden: it is
# the old name of "quick" and only exists for stored values.
ANSWER_FORMAT_ORDER: tuple[str, ...] = (
    "adaptive",
    "paragraph",
    "bullets",
    "conversational",
    "detailed",
    "star",
    "quick",
    "technical",
)

DEFAULT_ANSWER_FORMAT = "adaptive"

# Length is chosen separately from the format, so "Bullet points + Long" and
# "STAR + Short" are both possible.
ANSWER_LENGTHS: dict[str, dict[str, object]] = {
    "short": {
        "label": "Short",
        "num_predict": 120,
        "instruction": (
            "Keep the whole answer short: at most 50 words, one idea in one or two "
            "sentences. If the format needs labelled parts (STAR), give each part a "
            "single short sentence."
        ),
    },
    "medium": {
        "label": "Medium",
        "num_predict": 200,
        "instruction": (
            "Keep the answer a medium length: about 80-130 words. A simple question gets "
            "2-4 sentences, a technical one 3-5, a behavioural one 4-6 when the excerpts "
            "support it."
        ),
    },
    "long": {
        "label": "Long",
        "num_predict": 380,
        "instruction": (
            "Be thorough: about 160-230 words, with concrete examples where the excerpts "
            "support them. Do not pad with generic advice."
        ),
    },
}

ANSWER_LENGTH_ORDER: tuple[str, ...] = ("short", "medium", "long")
DEFAULT_ANSWER_LENGTH = "medium"


def format_instruction(style: str | None) -> str:
    """The system instruction for a format key (falls back to the default)."""
    key = (style or DEFAULT_ANSWER_FORMAT).strip().lower()
    resolved = key if key in ANSWER_FORMATS else DEFAULT_ANSWER_FORMAT
    return f"OUTPUT FORMAT ({resolved}): {ANSWER_FORMATS[resolved]['instruction']}"


def length_instruction(length: str | None) -> str:
    """The system instruction for a length key (falls back to the default)."""
    key = (length or DEFAULT_ANSWER_LENGTH).strip().lower()
    resolved = key if key in ANSWER_LENGTHS else DEFAULT_ANSWER_LENGTH
    return f"ANSWER LENGTH ({resolved}): {ANSWER_LENGTHS[resolved]['instruction']}"


def num_predict_for(length: str | None) -> int:
    """Token budget for a length key."""
    key = (length or DEFAULT_ANSWER_LENGTH).strip().lower()
    spec = ANSWER_LENGTHS.get(key) or ANSWER_LENGTHS[DEFAULT_ANSWER_LENGTH]
    return int(spec["num_predict"])  # type: ignore[arg-type]
