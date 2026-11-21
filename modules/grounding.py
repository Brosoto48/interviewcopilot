"""
Keeps answers factual and speakable.

Three jobs, all pure text logic so they are testable without a model:

1. ``build_profile_brief`` turns the uploaded resume into a short, labelled
   brief (education, experience, skills, achievements). The brief is put in
   *every* prompt, because retrieval alone fails on broad questions - "Tell me
   about yourself" contains no resume words to match, so the old app sent the
   model an empty context and the model filled the gap with invented
   experience or with interview coaching ("Think about a time when ...").

2. ``sanitize_answer`` removes the sentences the app must never show: meta
   commentary about the resume and generic coaching instructions. Whatever is
   left is something the candidate can say out loud.

3. ``AnswerStreamFilter`` applies the same rule while tokens are streaming: a
   sentence that starts like a banned phrase is held back until it is clear
   whether it is one, so the coaching text never appears even for a moment.
   Everything else passes straight through, so streaming stays instant.

The prompt (``modules.answer_engine.SYSTEM_PROMPT``) is the primary control;
this module is the safety net for a small model that ignores instructions.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Resume -> short profile brief
# ---------------------------------------------------------------------------
# label -> words that identify that part of a resume
_SECTION_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "EDUCATION",
        (
            "education", "educational background", "academic background",
            "bachelor", "master", "university", "college", "degree",
        ),
    ),
    (
        "EXPERIENCE",
        (
            "experience", "work experience", "employment", "work history",
            "professional background", "career history",
        ),
    ),
    (
        "SKILLS",
        (
            "skills", "technical skills", "core competencies", "competencies",
            "tools", "proficiencies", "technologies",
        ),
    ),
    (
        "ACHIEVEMENTS",
        (
            "achievement", "achievements", "awards", "award", "certification",
            "certifications", "honors", "accomplishments",
        ),
    ),
    (
        "PROJECTS",
        ("projects", "project experience", "portfolio"),
    ),
    (
        "SUMMARY",
        ("summary", "professional summary", "objective", "career objective", "profile"),
    ),
)

_SECTION_ORDER = ("SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS", "ACHIEVEMENTS", "PROJECTS")
# Per-section cap: enough for real facts, small enough that the prompt stays
# quick to evaluate on a small local model.
_SECTION_CHARS = {
    "SUMMARY": 180,
    "EDUCATION": 200,
    "EXPERIENCE": 460,
    "SKILLS": 260,
    "ACHIEVEMENTS": 160,
    "PROJECTS": 140,
}


def _match_section(line: str) -> str | None:
    """Which bucket a *heading-like* line belongs to (None when it is content)."""
    stripped = line.strip().strip(":").strip()
    if not stripped or len(stripped) > 40:
        return None
    lowered = stripped.lower()
    words = lowered.replace("-", " ").replace("|", " ").split()
    if len(words) > 4:
        return None
    for label, keywords in _SECTION_WORDS:
        for keyword in keywords:
            if lowered == keyword or keyword in words or lowered.startswith(keyword + " "):
                return label
    return None


def build_profile_brief(resume_text: str, max_chars: int = 1000) -> str:
    """A compact, labelled summary of the resume ('' when there is no resume).

    The output is plain labelled lines, not JSON: a 3B model follows it more
    reliably and it reads like the resume it came from.
    """
    text = (resume_text or "").strip()
    if not text:
        return ""

    buckets: dict[str, list[str]] = {label: [] for label in _SECTION_ORDER}
    current = "SUMMARY"
    loose: list[str] = []

    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        heading = _match_section(line)
        if heading is not None:
            current = heading
            continue
        if current == "SUMMARY" and not buckets["SUMMARY"]:
            loose.append(line)
        buckets[current].append(line)

    parts: list[str] = []
    for label in _SECTION_ORDER:
        lines = buckets[label]
        if not lines:
            continue
        joined = " | ".join(lines)
        limit = _SECTION_CHARS[label]
        if len(joined) > limit:
            joined = joined[:limit].rstrip(" |,") + " ..."
        parts.append(f"{label}: {joined}")

    if not parts:
        # No structure detected (a plain-text resume): use the opening lines.
        fallback = " | ".join(loose) if loose else " | ".join(text.splitlines())
        return fallback[:max_chars].strip()

    brief = "\n".join(parts)
    return brief[:max_chars].strip()


# ---------------------------------------------------------------------------
# Banned sentences (meta commentary and interview coaching)
# ---------------------------------------------------------------------------
# Each pattern matches a whole sentence the assistant must never say. They are
# the exact failure modes reported from the field.
BANNED_SENTENCE_PATTERNS: tuple[str, ...] = (
    r"your resume (?:doesn'?t|does not|didn'?t|did not|won'?t) ?(?:show|mention|include|list|indicate|contain|cover|have)",
    r"(?:the|your) resume (?:doesn'?t|does not) (?:show|mention|include|list|indicate|contain|cover|have)",
    r"answer (?:this )?from your (?:own )?experience",
    r"from your own experience",
    r"think about (?:a|the|one) (?:time|situation|moment|example|project|instance)",
    r"consider (?:a|the|one) (?:time|situation|project|example|instance)",
    r"you (?:should|could|can|might want to|may want to) (?:mention|describe|explain|highlight|talk about|discuss|share|say|use|include)",
    r"(?:in|for) your answer,? (?:you|mention|describe|explain|highlight|include|say)",
    r"your answer should",
    r"be sure to (?:mention|include|say|highlight|describe)",
    r"remember to \w+",
    r"be sure to \w+",
    r"this is a good (?:opportunity|chance) to",
    r"a good way to answer",
    r"here'?s how (?:you|to answer)",
    r"as an ai(?: language model)?",
    r"i (?:don'?t|do not) have access to",
    r"i (?:can'?t|cannot) (?:see|access) your resume",
    r"i'?m not able to (?:see|access)",
    r"note: (?:this|the) resume",
    r"you (?:haven'?t|have not) (?:provided|shared|mentioned)",
    r"feel free to (?:add|adjust|modify|customi[sz]e)",
    r"(?:tailor|adjust|customi[sz]e) (?:this|the answer|it) to",
)

_BANNED_RE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in BANNED_SENTENCE_PATTERNS)

# Sentence splitter: keep the punctuation, split on . ! ? and line breaks.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def is_banned_sentence(sentence: str) -> bool:
    """True when a sentence is commentary instead of an answer."""
    text = (sentence or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _BANNED_RE)


def sanitize_answer(text: str) -> tuple[str, list[str]]:
    """Drop banned sentences from a finished answer.

    Returns ``(clean_text, dropped_sentences)``. Line structure (bullet lists,
    STAR labels) is preserved: only the offending sentences are removed.
    """
    original = (text or "").strip()
    if not original:
        return "", []

    dropped: list[str] = []
    kept_lines: list[str] = []

    for line in original.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        # Bullet prefix is kept so the remaining points still read as a list.
        prefix = ""
        body = stripped
        for marker in ("- ", "* ", "• "):
            if stripped.startswith(marker):
                prefix, body = marker, stripped[len(marker):]
                break

        kept_sentences: list[str] = []
        for sentence in _SENTENCE_RE.split(body):
            sentence = sentence.strip()
            if not sentence:
                continue
            if is_banned_sentence(sentence):
                dropped.append(sentence)
                continue
            kept_sentences.append(sentence)

        if kept_sentences:
            kept_lines.append(prefix + " ".join(kept_sentences))
        elif not prefix:
            kept_lines.append("")

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), dropped


def has_banned_phrases(text: str) -> bool:
    """True when any banned sentence is present (used by the tests)."""
    return any(is_banned_sentence(sentence) for sentence in _SENTENCE_RE.split(text or ""))


def _literal_prefixes(patterns) -> tuple[str, ...]:
    """The fixed words at the start of each banned pattern (for the filter)."""
    literals: list[str] = []
    for pattern in patterns:
        head = pattern.split("(")[0]
        head = re.sub(r"[^a-z0-9 ]", " ", head.lower())
        head = " ".join(head.split())
        if len(head) >= 6:
            literals.append(head)
    return tuple(literals)


_BANNED_PREFIXES = _literal_prefixes(BANNED_SENTENCE_PATTERNS) + (
    "your resume",
    "your résumé",
    "answer this from",
    "a good way to",
    "here is how",
    "this is a good",
    "be sure to",
    "remember to",
    "you should",
    "in your answer",
)


def _strip_banned(text: str) -> tuple[str, int]:
    """Remove banned sentences from a chunk of text, keeping separators.

    Returns ``(clean_text, removed_count)``.
    """
    parts = re.split(r"((?<=[.!?])\s+|\n+)", text)
    out: list[str] = []
    removed = 0
    index = 0
    while index < len(parts):
        part = parts[index]
        if part and is_banned_sentence(part):
            removed += 1
            index += 2  # skip the separator that followed the sentence
            continue
        out.append(part)
        index += 1
    return "".join(out), removed


class AnswerStreamFilter:
    """Streaming guard: hold back text that could become a banned sentence.

    ``feed`` returns the text that is safe to show *now*. Only a short tail that
    is still a prefix of a banned phrase is held, so normal streaming passes
    through token by token; the hold costs one token, not one sentence.
    """

    HOLD_CHARS = 80

    def __init__(self, emit=None):
        self._emit = emit
        self._buffer = ""
        self.dropped = 0

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _hold_start(text: str) -> int:
        """Index from which text may still become a banned sentence.

        Scans the recent tail for the beginning of any banned phrase. Everything
        before that index is safe to show; from there on it is held.
        """
        tail_start = max(len(text) - AnswerStreamFilter.HOLD_CHARS, 0)
        core = text[tail_start:].lower().rstrip()
        hold: int | None = None
        for prefix in _BANNED_PREFIXES:
            for size in range(min(len(prefix), len(core)), 2, -1):
                if core.endswith(prefix[:size]):
                    start = len(core) - size
                    hold = start if hold is None else min(hold, start)
                    break
        if hold is None:
            return len(text)
        return tail_start + hold

    def _release(self, force: bool = False) -> str:
        text = self._buffer
        if not text:
            return ""

        hold_start = len(text) if force else self._hold_start(text)

        # A held banned sentence that has just finished must be dropped, not
        # released - otherwise "Your resume doesn't show this." would appear
        # as soon as the full stop arrived.
        if hold_start < len(text):
            held = text[hold_start:]
            match = re.match(r".*?[.!?](?=\s|$)", held, re.S)
            if match and is_banned_sentence(match.group(0)):
                self.dropped += 1
                text = text[:hold_start] + held[match.end():]
                self._buffer = text
                hold_start = len(text) if force else self._hold_start(text)

        ready = text[:hold_start]
        self._buffer = text[hold_start:]
        if not ready:
            return ""
        clean, removed = _strip_banned(ready)
        self.dropped += removed
        return clean

    # -- API ---------------------------------------------------------------
    def feed(self, piece: str) -> str:
        """Add a token; return the text that is safe to display."""
        if not piece:
            return ""
        self._buffer += piece
        safe = self._release()
        if safe and self._emit is not None:
            self._emit(safe)
        return safe

    def flush(self) -> str:
        """Release whatever is left (end of generation)."""
        text = self._release(force=True)
        if text and self._emit is not None:
            self._emit(text)
        self._buffer = ""
        return text


def honest_fallback(profile_brief: str = "") -> str:
    """A short, truthful line used only when sanitising removed everything."""
    topic = ""
    match = re.search(r"SKILLS:\s*([^|\n]+)", profile_brief or "", re.IGNORECASE)
    if match:
        topic = match.group(1).strip(" .,")
    if topic:
        return (
            f"I'd answer that with an example from my work in {topic}, "
            "but I want to describe the exact situation myself rather than guess."
        )
    return (
        "I'd like to answer that with a specific example from my own work - "
        "could we come back to it in a moment?"
    )
