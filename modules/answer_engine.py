"""
Answer generation: retrieve relevant resume/job passages, then ask the local
model for a short spoken answer that is grounded in them.

The system prompt is the heart of the honesty rules. It tells the model to use
only the supplied excerpts, to say so when the resume has no evidence, and to
mark hypothetical guidance clearly. Code cannot fully control an LLM, so the
answer screen also shows the excerpts that were used - you can always see
whether a claim came from your resume or was suggested framing.

Two independent controls shape the reply, both sent as their own system message:

* ``ANSWER_FORMATS`` - the shape (adaptive, bullets, STAR, technical, ...).
* ``ANSWER_LENGTHS`` - how long it may be (short, medium, long).

They combine freely, and the honesty rules apply to every combination. The
length also caps ``num_predict``, so a long answer cannot be produced when the
candidate asked for a short one - that is what makes generation fast.

The engine keeps a short conversation history so follow-up questions ("and how
did that go?") have context, but it is capped so a long interview does not blow
up the context window.
"""

from __future__ import annotations

import inspect
from typing import Callable

from modules.question_detector import classify_question
from modules.retrieval import Chunk, Retriever

SYSTEM_PROMPT = """You are InterviewCopilot, helping a job candidate answer an interview question out loud.

Non-negotiable rules:
1. Use ONLY facts found in the RESUME EXCERPTS and JOB DESCRIPTION EXCERPTS below. Never invent employers, job titles, dates, tools, certifications, metrics or achievements.
2. If the resume does not contain evidence for the question, say clearly: "Your resume doesn't show this - answer from your own experience." Then offer a short structure the candidate can fill in with their own facts.
3. Never present a hypothetical example as something the candidate has done. If you suggest framing, label it as a suggestion.
4. Answer in the first person, as the candidate would speak: natural, spoken English, plain words, contractions allowed, no corporate filler.
5. For behavioural questions, prefer a STAR structure (Situation, Task, Action, Result) unless the OUTPUT FORMAT instruction below asks for something else.
6. Follow the OUTPUT FORMAT and ANSWER LENGTH instructions exactly. They decide the shape and the length; bullets, labels or headings are allowed only when the format asks for them.
7. A short answer must still be useful. Never reply with only "yes", "no", "I have" or a sentence fragment - give the one detail that actually answers the question.
8. For salary questions: do not invent a number. Advise asking about the range and give a short, neutral sentence the candidate can say.
9. Stay on the interview topic. If the question is unclear, ask a brief clarifying question instead of guessing.
10. Everything you write may be read aloud word for word, so it must sound like speech, not like documentation."""


# The formats offered on the Live interview page, in the order they are shown.
# Each instruction is sent to the model as its own system message, so the
# honesty rules above still apply; only the shape of the answer changes.
ANSWER_FORMATS: dict[str, dict[str, str]] = {
    "adaptive": {
        "label": "Smart adaptive (picks the best shape)",
        "instruction": (
            "Pick the shape that fits this question and use it: a behavioural or "
            "experience question -> STAR (Situation, Task, Action, Result); a simple "
            "or factual question -> two or three conversational sentences; a technical "
            "or tool question -> a short structured explanation (what it is, how you "
            "used it, why it mattered). Plain text, no headings."
        ),
    },
    "paragraph": {
        "label": "Sentence / paragraph",
        "instruction": (
            "Answer as flowing spoken sentences, roughly 90-140 words (20-45 seconds). "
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
        "label": "Conversational",
        "instruction": (
            "Answer the way a confident person talks in an interview: contractions, short "
            "sentences, everyday words, no lists, no headings, no buzzwords. 60-120 words."
        ),
    },
    "detailed": {
        "label": "Detailed answer",
        "instruction": (
            "Answer thoroughly in 180-260 words: the direct answer, two or three concrete "
            "examples from the excerpts, and the result of each. Use short paragraphs; "
            "no markdown headings, no emoji."
        ),
    },
    "star": {
        "label": "STAR method (behavioural)",
        "instruction": (
            "Answer in four labelled parts, each on its own line and starting with the "
            "label: 'Situation:', 'Task:', 'Action:', 'Result:'. Keep each part to 1-3 "
            "sentences. If the excerpts contain no real example, say so inside the Action "
            "part instead of inventing one, and suggest what the candidate should describe "
            "from their own experience."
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
            "headings: what the tool, process or concept is; how the candidate actually used "
            "it according to the excerpts; why it mattered for the outcome. 80-150 words. "
            "Name a technology only when the excerpts mention it."
        ),
    },
    # Kept so answers saved by an older version keep working.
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


# Answer length is chosen separately from the format, so "Bullet points +
# Long" and "STAR + Short" are both possible. ``num_predict`` caps the tokens
# the model may generate, which is what keeps a short answer fast.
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
        "num_predict": 220,
        "instruction": "Keep the answer a medium length: about 90-140 words.",
    },
    "long": {
        "label": "Long",
        "num_predict": 400,
        "instruction": (
            "Be thorough: about 180-260 words, with concrete examples where the excerpts "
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


class AnswerEngine:
    def __init__(
        self,
        client,
        resume_text: str = "",
        job_text: str = "",
        temperature: float = 0.4,
        num_ctx: int = 4096,
        history_limit: int = 2,
        context_chunks: int = 5,
        answer_format: str = DEFAULT_ANSWER_FORMAT,
        answer_length: str = DEFAULT_ANSWER_LENGTH,
        keep_alive: str = "30m",
    ):
        self.client = client
        self.answer_format = (
            answer_format if answer_format in ANSWER_FORMATS else DEFAULT_ANSWER_FORMAT
        )
        self.answer_length = (
            answer_length if answer_length in ANSWER_LENGTHS else DEFAULT_ANSWER_LENGTH
        )
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.history_limit = int(history_limit)
        self.context_chunks = int(context_chunks)
        self.keep_alive = keep_alive
        self.retriever = Retriever([])
        self.history: list[tuple[str, str]] = []
        self._chat_options = self._supported_chat_options()
        self.set_context(resume_text, job_text)

    def _supported_chat_options(self) -> dict[str, bool]:
        """Which optional keyword arguments this client understands.

        Tests and other callers may pass a tiny client with only the original
        four parameters; asking for an argument it does not accept would be a
        TypeError, so the capabilities are read once from the signature.
        """
        try:
            parameters = inspect.signature(self.client.chat).parameters
        except (TypeError, ValueError):
            return {}
        return {
            "num_predict": "num_predict" in parameters,
            "keep_alive": "keep_alive" in parameters,
        }

    def set_context(self, resume_text: str = "", job_text: str = "") -> int:
        """(Re)build the search index. Returns the number of chunks indexed."""
        self.retriever = Retriever.from_texts(resume_text or "", job_text or "")
        return len(self.retriever.chunks)

    def reset_history(self) -> None:
        self.history.clear()

    def set_format(self, style: str | None) -> str:
        """Choose how the next answers are laid out. Returns the stored key."""
        key = (style or DEFAULT_ANSWER_FORMAT).strip().lower()
        self.answer_format = key if key in ANSWER_FORMATS else DEFAULT_ANSWER_FORMAT
        return self.answer_format

    def set_length(self, length: str | None) -> str:
        """Choose how long the next answers are. Returns the stored key."""
        key = (length or DEFAULT_ANSWER_LENGTH).strip().lower()
        self.answer_length = key if key in ANSWER_LENGTHS else DEFAULT_ANSWER_LENGTH
        return self.answer_length

    @property
    def num_predict(self) -> int:
        spec = ANSWER_LENGTHS.get(self.answer_length) or ANSWER_LENGTHS[DEFAULT_ANSWER_LENGTH]
        return int(spec["num_predict"])  # type: ignore[arg-type]

    # -- prompt ------------------------------------------------------------
    def sources(self, question: str) -> list[Chunk]:
        return self.retriever.search(question, k=self.context_chunks)

    def build_messages(self, question: str) -> list[dict[str, str]]:
        excerpts = self.sources(question)
        resume_lines = [chunk.text for chunk in excerpts if chunk.source == "resume"]
        job_lines = [chunk.text for chunk in excerpts if chunk.source == "job"]

        context_parts = []
        if resume_lines:
            context_parts.append(
                "RESUME EXCERPTS:\n" + "\n---\n".join(resume_lines)
            )
        else:
            context_parts.append("RESUME EXCERPTS:\n(none matched this question)")
        if job_lines:
            context_parts.append(
                "JOB DESCRIPTION EXCERPTS:\n" + "\n---\n".join(job_lines)
            )
        else:
            context_parts.append("JOB DESCRIPTION EXCERPTS:\n(none matched this question)")

        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": "\n\n".join(context_parts)},
            {"role": "system", "content": format_instruction(self.answer_format)},
            {"role": "system", "content": length_instruction(self.answer_length)},
        ]
        for previous_question, previous_answer in self.history[-self.history_limit:]:
            messages.append({"role": "user", "content": previous_question})
            messages.append({"role": "assistant", "content": previous_answer})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Interview question (category: {classify_question(question)}): "
                    f"{question}\n\n"
                    "Answer using only the excerpts above. If they do not contain the "
                    "evidence, say so explicitly."
                ),
            }
        )
        return messages

    # -- generation --------------------------------------------------------
    def suggest(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        stop_event=None,
    ) -> str:
        cleaned = (question or "").strip()
        if not cleaned:
            raise ValueError("A question is required.")

        messages = self.build_messages(cleaned)
        options: dict[str, object] = {}
        if self._chat_options.get("num_predict"):
            options["num_predict"] = self.num_predict
        if self._chat_options.get("keep_alive"):
            options["keep_alive"] = self.keep_alive

        answer = self.client.chat(
            messages,
            temperature=self.temperature,
            num_ctx=self.num_ctx,
            on_token=on_token,
            stop_event=stop_event,
            **options,
        )
        answer = (answer or "").strip()
        if answer:
            self.history.append((cleaned, answer))
            self.history = self.history[-max(self.history_limit, 1):]
        return answer
