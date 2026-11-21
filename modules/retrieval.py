"""
Local retrieval: pick the resume and job-description passages that matter for a
question.

No embeddings, no downloads, no model: a small TF-IDF (term frequency, inverse
document frequency) search over text chunks. For a two-document knowledge base
this is fast, deterministic and good enough - and it means the app works even
before the AI model has finished downloading.

Chunks keep their source ("resume" or "job") so the answer can cite where each
fact came from.

Two additions matter for interview accuracy:

* ``_SYNONYMS`` expands the question with the words a resume is likely to use
  ("discrepancy" -> "reconciliation"), so a naturally phrased question still
  reaches the right passage.
* ``Retriever.overview`` returns the first resume chunks. Broad questions such
  as "Tell me about yourself" contain no keywords at all, and before this the
  answer engine sent the model an empty context.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "will", "have", "has",
    "are", "you", "your", "our", "their", "they", "them", "his", "her", "its",
    "not", "but", "all", "any", "can", "may", "must", "should", "would",
    "could", "about", "into", "over", "under", "such", "than", "then", "there",
    "these", "those", "was", "were", "been", "being", "who", "whom", "which",
    "while", "work", "working", "role", "position", "job", "team", "teams",
    "including", "using", "use", "used", "ability", "strong", "excellent",
    "plus", "etc", "across", "within", "also", "well", "new", "other", "more",
    "most", "per", "years", "year", "experience", "experienced", "required",
    "requirements", "responsibilities", "preferred", "description", "company",
    "candidate", "opportunity", "benefits", "equal", "employer", "salary",
    "you'll", "we're", "i'm", "get", "one", "two", "our", "how", "what", "why",
    "when", "where", "did", "does", "doing", "yourself", "tell", "give",
}

# Term expansions so a question phrased differently still finds the fact. These
# only add query words; the documents themselves are never changed.
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "discrepancy": ("reconciliation", "mismatch", "variance", "error"),
    "discrepancies": ("reconciliation", "mismatch", "variance", "error"),
    "reconciliation": ("discrepancy", "mismatch", "variance"),
    "reconcile": ("reconciliation", "discrepancy", "mismatch"),
    "cleanse": ("cleansing", "cleaning", "validation"),
    "cleansing": ("cleaning", "validation", "standardization"),
    "deduplicate": ("duplicate", "deduplication"),
    "duplicate": ("deduplication", "validation"),
    "excel": ("spreadsheet", "xlookup", "pivot", "pivottables", "power", "query"),
    "spreadsheet": ("excel", "pivot"),
    "pivot": ("pivottables", "excel"),
    "sql": ("query", "database", "select", "joins"),
    "database": ("sql", "query"),
    "mdm": ("master", "data", "stewardship"),
    "stewardship": ("master", "data", "governance"),
    "dashboard": ("tableau", "power", "bi", "report"),
    "tableau": ("dashboard", "visualization", "report"),
    "quality": ("validation", "accuracy", "audit", "check"),
    "validation": ("quality", "check", "verify"),
    "purchase": ("order", "po", "procurement"),
    "supplier": ("vendor", "buyer", "procurement"),
    "vendor": ("supplier", "buyer"),
    "intern": ("internship", "training"),
    "internship": ("intern", "training"),
    "analytics": ("analysis", "reporting", "insight"),
    "reporting": ("report", "dashboard", "analysis"),
    "mistake": ("error", "issue", "incorrect"),
    "conflict": ("disagreement", "difficult", "stakeholder"),
}


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str  # "resume" | "job"

    @property
    def label(self) -> str:
        return "Resume" if self.source == "resume" else "Job description"


def tokenize(text: str) -> list[str]:
    tokens = []
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group(0).strip("._-")
        if len(token) < 2 or token in _STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def expand_query(tokens: set[str]) -> set[str]:
    """Add the synonyms of every query word (never touches the documents)."""
    expanded = set(tokens)
    for token in list(tokens):
        expanded.update(_SYNONYMS.get(token, ()))
    return expanded


def chunk_text(text: str, source: str, max_chars: int = 420, min_chars: int = 20) -> list[Chunk]:
    """Split text into readable chunks, keeping bullet lines together."""
    chunks: list[Chunk] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if len(buffer.strip()) >= min_chars:
            chunks.append(Chunk(buffer.strip(), source))
        buffer = ""

    for raw_line in (text or "").splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        while len(line) > max_chars:
            head, line = line[:max_chars], line[max_chars:]
            if buffer:
                flush()
            chunks.append(Chunk(head.strip(), source))
        if not buffer:
            buffer = line
        elif len(buffer) + len(line) + 1 <= max_chars:
            buffer = f"{buffer}\n{line}"
        else:
            flush()
            buffer = line
    flush()
    return chunks


class Retriever:
    """TF-IDF search over a small set of chunks."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self._term_counts = [Counter(tokenize(chunk.text)) for chunk in self.chunks]
        self._doc_freq: Counter[str] = Counter()
        for counts in self._term_counts:
            self._doc_freq.update(counts.keys())
        self._total = max(len(self.chunks), 1)

    @classmethod
    def from_texts(
        cls,
        resume_text: str = "",
        job_text: str = "",
        max_chars: int = 420,
    ) -> "Retriever":
        chunks = chunk_text(resume_text, "resume", max_chars=max_chars)
        chunks += chunk_text(job_text, "job", max_chars=max_chars)
        return cls(chunks)

    def is_empty(self) -> bool:
        return not self.chunks

    def overview(self, k: int = 3) -> list[Chunk]:
        """The opening resume chunks, used when a question matches nothing.

        Resumes put the summary and the most recent role first, which is the
        right context for "tell me about yourself" and for behavioural
        questions that share no keywords with the CV.
        """
        resume_chunks = [chunk for chunk in self.chunks if chunk.source == "resume"]
        pool = resume_chunks or self.chunks
        return pool[: max(int(k), 0)]

    def _idf(self, token: str) -> float:
        return math.log((1 + self._total) / (1 + self._doc_freq.get(token, 0))) + 1.0

    def score(self, query_tokens: set[str], index: int) -> float:
        counts = self._term_counts[index]
        total = sum(counts.values()) or 1
        score = 0.0
        for token, count in counts.items():
            if token in query_tokens:
                score += (count / total) * self._idf(token)
        # Slight preference for shorter, denser passages.
        return score / math.sqrt(max(total, 1))

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        query_tokens = expand_query(set(tokenize(query)))
        if not query_tokens or not self.chunks:
            return []
        scored = [
            (self.score(query_tokens, index), index)
            for index in range(len(self.chunks))
        ]
        scored = [item for item in scored if item[0] > 0]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.chunks[index] for _score, index in scored[: max(k, 0)]]
