"""
The live interview session: transcript in, detected questions out.

This holds no Qt and no audio code, so the whole pipeline can be tested with
plain strings. The UI feeds recognised speech in with ``add_transcript`` and
gets a detected question back (or ``None``); ``ask`` forwards a question to the
answer engine.

Interviewer-only transcript
---------------------------
Speaker identity does not come from guessing: the app records the interviewer
from the system audio (WASAPI loopback) and the candidate from the microphone,
so each window already arrives labelled. This class uses that label strictly:

* only interviewer speech is written to ``lines`` - the visible transcript, the
  copied text and the exported file are all built from ``lines``;
* the candidate's own speech is kept in ``candidate_lines`` for one purpose
  only: the manual "that was the interviewer" correction, for the cases where
  the interviewer came through the microphone (a phone call on speaker, a
  broken loopback device);
* your speech can never produce a question, so it never triggers an answer.

Two accuracy rules live here:

* A question is only handed to the AI when it is *complete*. Recognisers split
  speech at window boundaries, so a fragment that starts a question but has no
  ending ("how do you measure") is held and joined with the next fragment
  instead of being answered as if it were finished.
* When both sides talk at the same time, the interviewer's line is marked as
  overlapping rather than dropped or presented as certain, and a microphone line
  that merely echoes the speakers is recognised as an echo instead of being
  offered back as "your" speech.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable

from modules.question_detector import QuestionDetector, looks_like_unfinished_question
from modules.streaming import format_timestamp, merge_overlapping_text

INTERVIEWER = "interviewer"
CANDIDATE = "candidate"
SPEAKER_LABELS = {INTERVIEWER: "Interviewer", CANDIDATE: "You"}

# A held fragment longer than this is treated as a (long) question rather than
# waiting forever for a "?" that may never come.
MAX_HELD_WORDS = 45

# Candidate speech this close to an interviewer line counts as overlapping.
OVERLAP_SECONDS = 3.0

# How similar a microphone line must be to an interviewer line before it is
# treated as the speakers leaking into the microphone (no headphones).
ECHO_SIMILARITY = 0.62

# Your speech is only kept so it can be corrected; it is never displayed.
MAX_CANDIDATE_LINES = 400


class NoAnswerEngine(RuntimeError):
    """The local AI model is not configured yet."""


@dataclass
class TranscriptLine:
    speaker: str
    text: str
    start: float | None = None
    # True when the microphone was also picking up speech at the same moment.
    overlap: bool = False

    def render(self) -> str:
        label = SPEAKER_LABELS.get(self.speaker, self.speaker)
        if self.overlap:
            label = f"{label} (overlapping speech)"
        if self.start is None:
            return f"{label}: {self.text}"
        return f"[{format_timestamp(self.start)}] {label}: {self.text}"


def _similar(left: str, right: str) -> float:
    return SequenceMatcher(None, left.strip().lower(), right.strip().lower()).ratio()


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
        # Interviewer speech only: this is what the transcript shows and exports.
        self.lines: list[TranscriptLine] = []
        # Your own speech, kept private for the speaker correction only.
        self.candidate_lines: list[TranscriptLine] = []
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
        by the UI but never stored and never analysed. Candidate speech is
        stored privately and never becomes part of the transcript.
        """
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return None
        if not final:
            return None

        if speaker != INTERVIEWER:
            self._remember_candidate(cleaned, start)
            return None

        if self.pending_question:
            held = self.pending_question
            cleaned = merge_overlapping_text(held, cleaned).strip()
            self.pending_question = ""
            # The held fragment was already shown; replace it instead of
            # showing the same words twice in the transcript.
            if self.lines and self.lines[-1].speaker == INTERVIEWER and self.lines[-1].text == held:
                self.lines[-1] = TranscriptLine(
                    INTERVIEWER, cleaned, self.lines[-1].start or start,
                    self.lines[-1].overlap,
                )
            else:
                self.lines.append(
                    TranscriptLine(INTERVIEWER, cleaned, start, self._overlaps(start))
                )
        else:
            self.lines.append(
                TranscriptLine(INTERVIEWER, cleaned, start, self._overlaps(start))
            )
        if len(self.lines) > self.max_lines:
            self.lines = self.lines[-self.max_lines:]

        if looks_like_unfinished_question(cleaned) and len(cleaned.split()) <= MAX_HELD_WORDS:
            # Wait for the rest of the sentence before asking the AI.
            self.pending_question = cleaned
            return None

        detected = self.detector.feed(cleaned, speaker)
        if detected is not None:
            self.questions.append(detected)
        return detected

    def _remember_candidate(self, text: str, start: float | None) -> None:
        self.candidate_lines.append(TranscriptLine(CANDIDATE, text, start))
        if len(self.candidate_lines) > MAX_CANDIDATE_LINES:
            self.candidate_lines = self.candidate_lines[-MAX_CANDIDATE_LINES:]

    def _is_echo(self, line: TranscriptLine) -> bool:
        """True when a microphone line is really the speakers leaking in.

        Without headphones the microphone hears the interviewer too. Those lines
        must not be counted as "you spoke" (that would mark real questions as
        overlapping) and must not be offered as a correction.
        """
        for interviewer_line in reversed(self.lines[-4:]):
            if interviewer_line.text == line.text:
                return True
            if _similar(interviewer_line.text, line.text) >= ECHO_SIMILARITY:
                return True
            # Whole-sentence containment only: a two-word answer such as
            # "data management" is not an echo of a question that contains it.
            if len(line.text) >= 18 and line.text.lower() in interviewer_line.text.lower():
                return True
        return False

    def _overlaps(self, start: float | None) -> bool:
        """Was the candidate also speaking when this line started?"""
        if start is None:
            return False
        for line in reversed(self.candidate_lines[-6:]):
            if line.start is None:
                continue
            if abs(line.start - start) > OVERLAP_SECONDS:
                continue
            if self._is_echo(line):
                continue
            return True
        return False

    # -- speaker correction ------------------------------------------------
    def last_candidate_text(self) -> str:
        """Your most recent sentence that could be re-labelled, or ''."""
        for line in reversed(self.candidate_lines):
            if self._is_echo(line):
                continue
            if line.text.strip():
                return line.text
        return ""

    def promote_last_candidate(self) -> tuple[TranscriptLine, dict[str, str] | None] | None:
        """Re-label your last sentence as the interviewer's and analyse it.

        Used when automatic attribution is wrong - for example the interviewer
        is heard through the microphone because there is no loopback device.
        Returns ``(line, detected_question)`` or ``None`` when there is nothing
        to promote.
        """
        while self.candidate_lines:
            line = self.candidate_lines.pop()
            if self._is_echo(line) or not line.text.strip():
                continue
            promoted = TranscriptLine(INTERVIEWER, line.text, line.start)
            self.lines.append(promoted)
            if len(self.lines) > self.max_lines:
                self.lines = self.lines[-self.max_lines:]
            detected = self.detector.feed(promoted.text, INTERVIEWER)
            if detected is not None:
                self.questions.append(detected)
            return promoted, detected
        return None

    def transcript_text(self) -> str:
        """The visible/exportable transcript: interviewer speech only."""
        return "\n".join(line.render() for line in self.lines)

    def clear(self) -> None:
        self.lines.clear()
        self.candidate_lines.clear()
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
