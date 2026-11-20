"""
Detect interview questions in live speech (pure text logic, fully testable).

Speech recognition gives us fragments, so detection is forgiving:

* a line ending in "?" is a question,
* a line starting with an interrogative ("what", "how") or a request phrase
  ("tell me", "walk me through", "describe") is a question,
* two fragments of the same question spoken close together are de-duplicated,
* only the interviewer's speech is considered (system audio, not your mic).

The answer engine does not depend on any of this; it is a filter that keeps the
screen quiet while someone is talking.
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from typing import Callable

_STARTERS = (
    "what", "what's", "whats", "why", "why'd", "how", "how's", "hows",
    "when", "where", "who", "whom", "whose", "which",
    "can you", "could you", "would you", "will you", "do you", "did you",
    "does", "have you", "has", "had", "are you", "were you", "is it",
    "is there", "tell me", "walk me through", "talk me through", "talk about",
    "describe", "explain", "give me an example", "share an example",
    "help me understand", "suppose", "imagine",
)

_LEAD_INS = (
    "so", "and", "okay", "ok", "um", "uh", "well", "now", "then", "alright",
    "right", "great", "thanks",
)

# Speech recognition often produces half a sentence. These endings mean the
# question has not finished yet, so we wait for the next fragment.
_INCOMPLETE_ENDINGS = (
    "do you", "can you", "could you", "would you", "will you", "are you",
    "were you", "have you", "did you", "does", "do", "is", "are",
    "tell me", "talk about", "describe", "explain", "what is", "what are",
    "what do", "how do", "how does", "how would", "why do", "and", "or",
    "the", "a", "to", "of", "in", "about",
)

_PUNCT = re.compile(r"[\s\.\,\!\?\;\:\-\u2013\u2014]+$")

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Salary Expectations", ("salary", "compensation", "pay", "package", "expect to earn")),
    ("Career Goals", ("five years", "3-5 years", "career goal", "where do you see", "long term")),
    ("Strengths and Weaknesses", ("strength", "weakness", "improve about yourself", "best at")),
    ("HR", ("leaving", "notice period", "start date", "relocate", "availability", "current role")),
    ("Data Quality", ("data quality", "validation", "duplicate", "clean", "accuracy of data")),
    ("Master Data Management", ("master data", "mdm", "golden record", "stewardship")),
    ("SQL", ("sql", "join", "query", "database table", "stored procedure")),
    ("Excel", ("excel", "pivot", "vlookup", "xlookup", "spreadsheet", "macro")),
    ("Power BI", ("power bi", "dax", "dashboard", "visual")),
    ("Data Analysis", ("data analysis", "analyze", "analyse", "insight", "metric", "kpi", "trend")),
    ("Introduction", ("tell me about yourself", "walk me through your resume", "who you are")),
    ("Behavioral", ("tell me about a time", "example of", "describe a situation", "disagreed", "mistake", "deadline", "conflict")),
    ("Situational", ("what would you do", "how would you handle", "if you were", "suppose", "imagine")),
)


def normalize_question(text: str) -> str:
    """Lowercase, strip filler lead-ins and trailing punctuation."""
    cleaned = " ".join((text or "").split()).strip().lower()
    cleaned = _PUNCT.sub("", cleaned)

    changed = True
    while changed:
        changed = False
        for lead in sorted(_LEAD_INS, key=len, reverse=True):
            match = re.match(rf"^{re.escape(lead)}\b[\s,]*", cleaned)
            if match and match.end() < len(cleaned):
                cleaned = cleaned[match.end():].lstrip(" ,")
                changed = True
    return cleaned


def is_question(text: str, min_words: int = 3) -> bool:
    cleaned = normalize_question(text)
    if len(cleaned.split()) < min_words:
        return False
    if any(
        cleaned == ending or cleaned.endswith(" " + ending)
        for ending in _INCOMPLETE_ENDINGS
    ):
        return False
    if "?" in (text or ""):
        return True
    return any(cleaned == starter or cleaned.startswith(starter + " ") for starter in _STARTERS)


def starts_like_question(text: str) -> bool:
    """True when the words look like the beginning of a question."""
    cleaned = normalize_question(text)
    if not cleaned:
        return False
    return any(cleaned == starter or cleaned.startswith(starter + " ") for starter in _STARTERS)


def looks_like_unfinished_question(text: str, min_words: int = 2) -> bool:
    """A question that was cut in half by a window boundary.

    Recognisers cut audio into windows, so "how do you" arrives without the rest
    of the sentence. Answering that fragment wastes the AI's time and gives the
    user a useless answer, so the session holds it until the next window.
    """
    if "?" in (text or ""):
        return False
    if is_question(text, min_words=min_words):
        return False
    cleaned = normalize_question(text)
    words = cleaned.split()
    if len(words) < min_words:
        return False
    return starts_like_question(cleaned)


def classify_question(text: str) -> str:
    lowered = " " + normalize_question(text) + " "
    for category, patterns in _CATEGORY_RULES:
        if any(pattern in lowered for pattern in patterns):
            return category
    if "?" in (text or ""):
        return "General"
    return "General"


def _dedupe_key(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", normalize_question(text))


class QuestionDetector:
    """Turn a stream of transcript lines into unique interview questions."""

    def __init__(
        self,
        cooldown_seconds: float = 8.0,
        duplicate_window: float = 180.0,
        similarity: float = 0.86,
        history_size: int = 40,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cooldown_seconds = float(cooldown_seconds)
        self.duplicate_window = float(duplicate_window)
        self.similarity = float(similarity)
        self.history_size = int(history_size)
        self._clock = clock
        self._recent: list[tuple[str, float]] = []

    def reset(self) -> None:
        self._recent.clear()

    def feed(self, text: str, speaker: str = "interviewer") -> dict[str, str] | None:
        if speaker != "interviewer":
            return None
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned or not is_question(cleaned):
            return None

        key = _dedupe_key(cleaned)
        if not key:
            return None

        now = self._clock()
        if self._is_duplicate(key, now):
            return None

        self._recent.append((key, now))
        if len(self._recent) > self.history_size:
            self._recent = self._recent[-self.history_size:]

        return {"question": cleaned, "category": classify_question(cleaned)}

    def _is_duplicate(self, key: str, now: float) -> bool:
        for previous, stamp in reversed(self._recent):
            age = now - stamp
            if age > self.duplicate_window:
                continue
            if key == previous:
                return True
            if age <= self.cooldown_seconds:
                # A growing fragment of the same sentence: "how do you" -> "how do you measure data quality"
                if key in previous or previous in key:
                    return True
                if SequenceMatcher(None, key, previous).ratio() >= self.similarity:
                    return True
        return False
