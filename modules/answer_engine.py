"""
Answer generation: retrieve relevant resume/job passages, then ask the local
model for a short spoken answer that is grounded in them.

The system prompt is the heart of the honesty rules. It tells the model to use
only the supplied excerpts, to say so when the resume has no evidence, and to
mark hypothetical guidance clearly. Code cannot fully control an LLM, so the
answer screen also shows the excerpts that were used - you can always see
whether a claim came from your resume or was suggested framing.

The engine keeps a short conversation history so follow-up questions ("and how
did that go?") have context, but it is capped so a long interview does not blow
up the context window.
"""

from __future__ import annotations

from typing import Callable

from modules.question_detector import classify_question
from modules.retrieval import Chunk, Retriever

SYSTEM_PROMPT = """You are InterviewCopilot, helping a job candidate answer an interview question out loud.

Non-negotiable rules:
1. Use ONLY facts found in the RESUME EXCERPTS and JOB DESCRIPTION EXCERPTS below. Never invent employers, job titles, dates, tools, certifications, metrics or achievements.
2. If the resume does not contain evidence for the question, say clearly: "Your resume doesn't show this - answer from your own experience." Then offer a short structure the candidate can fill in with their own facts.
3. Never present a hypothetical example as something the candidate has done. If you suggest framing, label it as a suggestion.
4. Answer in the first person, as the candidate would speak: natural, spoken English, about 90-140 words (20-45 seconds).
5. For behavioural questions use STAR: briefly Situation and Task, then Action, then Result. Do not print the letters STAR unless it helps.
6. No markdown headings, no bullet symbols, no emoji. Plain sentences that can be read aloud.
7. For salary questions: do not invent a number. Advise asking about the range and give a short, neutral sentence the candidate can say.
8. Stay on the interview topic. If the question is unclear, ask a brief clarifying question instead of guessing."""


class AnswerEngine:
    def __init__(
        self,
        client,
        resume_text: str = "",
        job_text: str = "",
        temperature: float = 0.4,
        num_ctx: int = 4096,
        history_limit: int = 3,
        context_chunks: int = 5,
    ):
        self.client = client
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.history_limit = int(history_limit)
        self.context_chunks = int(context_chunks)
        self.retriever = Retriever([])
        self.history: list[tuple[str, str]] = []
        self.set_context(resume_text, job_text)

    def set_context(self, resume_text: str = "", job_text: str = "") -> int:
        """(Re)build the search index. Returns the number of chunks indexed."""
        self.retriever = Retriever.from_texts(resume_text or "", job_text or "")
        return len(self.retriever.chunks)

    def reset_history(self) -> None:
        self.history.clear()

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
        answer = self.client.chat(
            messages,
            temperature=self.temperature,
            num_ctx=self.num_ctx,
            on_token=on_token,
            stop_event=stop_event,
        )
        answer = (answer or "").strip()
        if answer:
            self.history.append((cleaned, answer))
            self.history = self.history[-max(self.history_limit, 1):]
        return answer
