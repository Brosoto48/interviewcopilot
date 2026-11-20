"""
The live interview session: transcript in, detected questions out.

This holds no Qt and no audio code, so the whole pipeline can be tested with
plain strings. The UI feeds recognised speech in with ``add_transcript`` and
gets a detected question back (or ``None``); ``ask`` forwards a question to the
answer engine.

Speaker matters: only ``interviewer`` lines can produce a question, so anything
your own microphone picks up from you is never mistaken for a question.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from modules.question_detector import QuestionDetector

INTERVIEWER = "interviewer"
CANDIDATE = "candidate"
SPEAKER_LABELS = {INTERVIEWER: "Interviewer", CANDIDATE: "You"}


class NoAnswerEngine(RuntimeError):
    """The local AI model is not configured yet."""


@dataclass
class TranscriptLine:
    speaker: str
    text: str

    def render(self) -> str:
        return f"{SPEAKER_LABELS.get(self.speaker, self.speaker)}: {self.text}"


class LiveSession:
    def __init__(
        self,
        detector: QuestionDetector | None = None,
        answer_engine=None,
        max_lines: int = 400,
    ):
        self.detector = detector or QuestionDetector()
        self.answer_engine = answer_engine
        self.max_lines = int(max_lines)
        self.lines: list[TranscriptLine] = []
        self.questions: list[dict[str, str]] = []

    # -- transcript --------------------------------------------------------
    def add_transcript(self, text: str, speaker: str = INTERVIEWER) -> dict[str, str] | None:
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return None

        self.lines.append(TranscriptLine(speaker, cleaned))
        if len(self.lines) > self.max_lines:
            self.lines = self.lines[-self.max_lines:]

        detected = self.detector.feed(cleaned, speaker)
        if detected is not None:
            self.questions.append(detected)
        return detected

    def transcript_text(self) -> str:
        return "\n".join(line.render() for line in self.lines)

    def clear(self) -> None:
        self.lines.clear()
        self.questions.clear()
        self.detector.reset()

    # -- answers -----------------------------------------------------------
    def ask(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        stop_event=None,
    ) -> str:
        if self.answer_engine is None:
            raise NoAnswerEngine(
                "The AI model is not connected yet.\n\n"
                "Open Settings, check the Ollama address, and click 'Test connection'."
            )
        return self.answer_engine.suggest(
            question, on_token=on_token, stop_event=stop_event
        )
