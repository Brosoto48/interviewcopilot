"""
Answer generation: retrieve relevant resume/job passages, then ask the local
model for a short spoken answer that is grounded in them.

The system prompt is the heart of the honesty rules. It tells the model to use
only the supplied excerpts, to say so when the resume has no evidence, and to
mark hypothetical guidance clearly. Code cannot fully control an LLM, so the
answer screen also shows the excerpts that were used - you can always see
whether a claim came from your resume or was suggested framing.

Two independent controls shape the reply, both sent as their own system message:
the answer format (see ``modules.answer_formats``) and the answer length. They
combine freely and the honesty rules apply to every combination. The length also
caps ``num_predict``, so a long answer cannot be produced when the candidate
asked for a short one - that is what makes a short answer fast.

The engine keeps a short conversation history so follow-up questions ("and how
did that go?") have context, but it is capped so a long interview does not blow
up the context window.
"""

from __future__ import annotations

import inspect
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
from modules.question_detector import classify_question
from modules.retrieval import Chunk, Retriever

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
        return num_predict_for(self.answer_length)

    # -- prompt ------------------------------------------------------------
    def sources(self, question: str) -> list[Chunk]:
        return self.retriever.search(question, k=self.context_chunks)

    def build_messages(self, question: str) -> list[dict[str, str]]:
        excerpts = self.sources(question)
        resume_lines = [chunk.text for chunk in excerpts if chunk.source == "resume"]
        job_lines = [chunk.text for chunk in excerpts if chunk.source == "job"]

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
