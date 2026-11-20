"""
The live interview session: transcript in, detected questions out.

This holds no Qt and no audio code, so the whole pipeline can be tested with
plain strings. The UI feeds recognised speech in with ``add_transcript`` and
gets a detected question back (or ``None``); ``ask`` forwards a question to the
answer engine.

Two accuracy rules live here:

* Only the interviewer's speech (system audio) can produce a question, so your
  own voice is never mistaken for one.
* A question is only handed to the AI when it is *complete*. Recognisers split
  speech at window boundaries, so a fragment that starts a question but has no
  ending ("how do you measure") is held and joined with the next fragment
  instead of being answered as if it were finished.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from modules.question_detector import QuestionDetector, looks_like_unfinished_question
from modules.streaming import format_timestamp, merge_overlapping_text

INTERVIEWER = "interviewer"
CANDIDATE = "candidate"
SPEAKER_LABELS = {INTERVIEWER: "Interviewer", CANDIDATE: "You"}

# A held fragment longer than this is treated as a (long) question rather than
# waiting forever for a "?" that may never come.
MAX_HELD_WORDS = 45


class NoAnswerEngine(RuntimeError):
    """The local AI model is not configured yet."""


@dataclass
class TranscriptLine:
    speaker: str
    text: str
    start: float | None = None

    def render(self) -> str:
        label = SPEAKER_LABELS.get(self.speaker, self.speaker)
        if self.start is None:
            return f"{label}: {self.text}"
        return f"[{format_timestamp(self.start)}] {label}: {self.text}"


class LiveSession:
    def __init__(
        self,
        detector: QuestionDetector | None = None,
        answer_engine=None,
        max_lines: int = 2000,
    ):
        self.detector = detector or QuestionDetector()
        self.answer_engine = answer_engine
        self.max_lines = int(max_lines)
        self.lines: list[TranscriptLine] = []
        self.questions: list[dict[str, str]] = []
        self.pending_question = ""

    # -- transcript --------------------------------------------------------
    def add_transcript(
        self,
        text: str,
        speaker: str = INTERVIEWER,
        final: bool = True,
        start: float | None = None,
    ) -> dict[str, str] | None:
        """Add recognised speech.

        ``final=False`` marks a partial (still being decoded) line: it is shown
        by the UI but never stored and never analysed.
        """
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return None
        if not final:
            return None

        if speaker == INTERVIEWER and self.pending_question:
            held = self.pending_question
            cleaned = merge_overlapping_text(held, cleaned).strip()
            self.pending_question = ""
            # The held fragment was already shown; replace it instead of
            # showing the same words twice in the transcript.
            if self.lines and self.lines[-1].speaker == INTERVIEWER and self.lines[-1].text == held:
                self.lines[-1] = TranscriptLine(speaker, cleaned, self.lines[-1].start or start)
            else:
                self.lines.append(TranscriptLine(speaker, cleaned, start))
        else:
            self.lines.append(TranscriptLine(speaker, cleaned, start))
        if len(self.lines) > self.max_lines:
            self.lines = self.lines[-self.max_lines:]

        if speaker != INTERVIEWER:
            return None

        if looks_like_unfinished_question(cleaned) and len(cleaned.split()) <= MAX_HELD_WORDS:
            # Wait for the rest of the sentence before asking the AI.
            self.pending_question = cleaned
            return None

        detected = self.detector.feed(cleaned, speaker)
        if detected is not None:
            self.questions.append(detected)
        return detected

    def transcript_text(self) -> str:
        return "\n".join(line.render() for line in self.lines)

    def clear(self) -> None:
        self.lines.clear()
        self.questions.clear()
        self.pending_question = ""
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
