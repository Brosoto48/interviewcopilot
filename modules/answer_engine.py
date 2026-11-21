"""
Answer generation: retrieve relevant resume/job passages, add a compact profile
brief built from the resume, then ask the local model for a short spoken answer.

The system prompt is the heart of the honesty rules: only the uploaded resume is
a source of truth, nothing may be invented (employers, tools, metrics,
achievements), and the answer may never be interview coaching. Code cannot fully
control an LLM, so ``modules.grounding`` is the safety net: it removes any
commentary sentence that still slips through, even while the answer streams, and
the answer screen shows which excerpts were used.

Two independent controls shape the reply, both sent as their own system message:
the answer format (see ``modules.answer_formats``) and the answer length. They
combine freely and the honesty rules apply to every combination. The length also
caps ``num_predict``, so a short answer cannot be produced when the candidate
asked for a short one - that is what makes a short answer fast.

The engine keeps a short conversation history so follow-up questions ("and how
did that go?") have context, but it is capped so a long interview does not blow
up the context window.
"""

from __future__ import annotations

import inspect
import logging
from typing import Callable

from modules.answer_formats import (  # re-exported for existing callers
    ANSWER_FORMAT_ORDER,
    ANSWER_FORMATS,
    ANSWER_LENGTH_ORDER,
    ANSWER_LENGTHS,
    DEFAULT_ANSWER_FORMAT,
    DEFAULT_ANSWER_LENGTH,
    format_instruction,
    length_instruction,
    num_predict_for,
)
from modules.grounding import (
    AnswerStreamFilter,
    build_profile_brief,
    honest_fallback,
    sanitize_answer,
)
from modules.question_detector import classify_question
from modules.retrieval import Chunk, Retriever

logger = logging.getLogger("interviewcopilot")

__all__ = [
    "ANSWER_FORMAT_ORDER",
    "ANSWER_FORMATS",
    "ANSWER_LENGTH_ORDER",
    "ANSWER_LENGTHS",
    "DEFAULT_ANSWER_FORMAT",
    "DEFAULT_ANSWER_LENGTH",
    "AnswerEngine",
    "SYSTEM_PROMPT",
    "format_instruction",
    "length_instruction",
]

SYSTEM_PROMPT = """You write exactly what the candidate says out loud in a job interview.

FACTS
1. The uploaded resume is the only source of truth: use only employers, titles, dates, tools, skills, education, numbers and achievements found in CANDIDATE PROFILE or RESUME EXCERPTS. Never invent, upgrade or round up.
2. The job description only says what to emphasise; never claim a skill or responsibility because the job asks for it.
3. Never invent a metric, percentage, count or duration. A number may appear only if it is written in the excerpts; otherwise describe the result in words. Basic knowledge stays basic.

WHAT TO WRITE
4. Only first person spoken English with contractions and plain words. No headings, markdown, notes or commentary about the resume.
5. Forbidden: "your resume doesn't show this", "answer from your own experience", "think about a time when", "consider a project where", "you should mention", "be sure to" - no interview coaching at all.
6. No exact example in the excerpts? Answer with the closest documented experience, in general terms and fully true to them. Add at most one short bracketed cue such as "(name the client)" if one personal detail is essential.
7. Behavioural question: STAR order (situation, task, action, result) as flowing sentences, every detail from the excerpts.
8. "Tell me about yourself": spoken introduction - education, relevant experience and what the candidate actually did, main technical skills, one supported achievement, why it fits this job. 30-60 seconds, never a resume recital.
9. Answer in English; if the question is in Filipino or Taglish, answer in natural Taglish.
10. Follow the OUTPUT FORMAT and ANSWER LENGTH instructions exactly; never pad with generic advice.
11. Salary: never invent a number - say you would like to know the range.
12. Unclear question: ask one short clarifying question. Every sentence must be sayable."""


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
        self.profile_brief = ""
        self.history: list[tuple[str, str]] = []
        self._chat_options = self._supported_chat_options()
        self.set_context(resume_text, job_text)

    def _supported_chat_options(self) -> dict[str, bool]:
        """Which optional keyword arguments this client understands.

        Tests and other callers may pass a tiny client with only the original
        parameters; asking for an argument it does not accept would be a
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
        """(Re)build the search index and the profile brief.

        The brief is computed once per document set (not per question), which
        is what keeps a broad question such as "Tell me about yourself" fast
        *and* grounded: retrieval has nothing to match there, so the brief is
        what gives the model the candidate's real background.
        """
        self.retriever = Retriever.from_texts(resume_text or "", job_text or "")
        self.profile_brief = build_profile_brief(resume_text or "")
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
        return num_predict_for(self.answer_length)

    # -- prompt ------------------------------------------------------------
    def _select_chunks(self, question: str) -> list[Chunk]:
        """Passages for a question, with a profile fallback.

        Keyword search returns nothing for broad questions ("Tell me about
        yourself" is made of stopwords) and very little for behavioural ones.
        In those cases the first resume chunks - summary, education, most
        recent role - are the right context, so they are added rather than
        letting the model answer from an empty prompt.
        """
        chunks = self.retriever.search(question, k=self.context_chunks)
        resume_hits = [chunk for chunk in chunks if chunk.source == "resume"]
        if resume_hits and classify_question(question) not in ("Introduction", "Behavioral"):
            return chunks

        extra = self.retriever.overview(3)
        seen: set[str] = set()
        merged: list[Chunk] = []
        for chunk in list(extra) + list(chunks):
            if chunk.text in seen:
                continue
            seen.add(chunk.text)
            merged.append(chunk)
        return merged[: self.context_chunks + 2]

    def sources(self, question: str) -> list[Chunk]:
        return self._select_chunks(question)

    # Context budget: a small local model spends real seconds evaluating every
    # prompt token, so the context is capped to the passages that can change the
    # answer. Three resume passages and two job passages were enough in testing
    # and keep the prompt well inside num_ctx=4096.
    MAX_RESUME_PASSAGES = 3
    MAX_JOB_PASSAGES = 2
    MAX_PASSAGE_CHARS = 360

    def build_messages(self, question: str) -> list[dict[str, str]]:
        excerpts = self._select_chunks(question)
        resume_lines = [
            chunk.text[: self.MAX_PASSAGE_CHARS]
            for chunk in excerpts
            if chunk.source == "resume"
        ][: self.MAX_RESUME_PASSAGES]
        job_lines = [
            chunk.text[: self.MAX_PASSAGE_CHARS]
            for chunk in excerpts
            if chunk.source == "job"
        ][: self.MAX_JOB_PASSAGES]

        context_parts = []
        if resume_lines:
            context_parts.append("RESUME EXCERPTS:\n" + "\n---\n".join(resume_lines))
        else:
            context_parts.append("RESUME EXCERPTS:\n(none matched this question)")
        if job_lines:
            context_parts.append(
                "JOB DESCRIPTION EXCERPTS:\n" + "\n---\n".join(job_lines)
            )
        else:
            context_parts.append(
                "JOB DESCRIPTION EXCERPTS:\n(none matched this question)"
            )

        if self.profile_brief:
            context_parts.insert(
                0,
                "CANDIDATE PROFILE (from the uploaded resume):\n" + self.profile_brief,
            )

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
                    "Answer using only the profile and excerpts above. If they do not "
                    "contain the exact example, answer with the closest documented "
                    "experience without inventing details."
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
        # Tokens are gated so a coaching sentence the model starts to write is
        # never shown, not even for a fraction of a second.
        gate = AnswerStreamFilter(emit=on_token) if on_token is not None else None
        options: dict[str, object] = {}
        if self._chat_options.get("num_predict"):
            options["num_predict"] = self.num_predict
        if self._chat_options.get("keep_alive"):
            options["keep_alive"] = self.keep_alive

        answer = self.client.chat(
            messages,
            temperature=self.temperature,
            num_ctx=self.num_ctx,
            on_token=(gate.feed if gate is not None else None),
            stop_event=stop_event,
            **options,
        )
        if gate is not None:
            gate.flush()

        # Second line of defence for a model that ignored the rules: remove any
        # commentary sentence that still slipped through.
        answer = (answer or "").strip()
        answer, dropped = sanitize_answer(answer)
        if dropped:
            logger.info("Removed %d coaching sentence(s) from the answer.", len(dropped))
        if not answer:
            answer = honest_fallback(self.profile_brief)
        if answer:
            self.history.append((cleaned, answer))
            self.history = self.history[-max(self.history_limit, 1):]
        return answer
