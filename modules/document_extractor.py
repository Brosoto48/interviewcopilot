"""
Document text extraction and resume structure detection.

Two jobs live here:

1. ``extract_text(path)``  -> plain text from PDF / DOCX / TXT.
2. ``parse_resume(text)``  -> a structured dictionary (summary, experience,
   skills, education, certifications, ...) built from that text.

Everything is heuristic and local: no cloud OCR, no paid services. Scanned
(image-only) PDFs contain no text layer, so they are rejected with a clear
message instead of producing garbage.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader

import config


class DocumentExtractionError(Exception):
    """Raised when a file cannot be read or contains no usable text."""


# ---------------------------------------------------------------------------
# Raw text extraction
# ---------------------------------------------------------------------------

def extract_text(path: str | Path) -> str:
    """Return normalized plain text for a supported document."""
    file_path = Path(path)
    if not file_path.is_file():
        raise DocumentExtractionError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        raw = _extract_pdf(file_path)
    elif suffix == ".docx":
        raw = _extract_docx(file_path)
    elif suffix in {".txt", ".md"}:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".doc":
        raise DocumentExtractionError(
            "Legacy .doc files are not supported. Open the file in Word and "
            "save it as .docx or PDF, then upload it again."
        )
    else:
        raise DocumentExtractionError(f"Unsupported file type: {suffix or '(none)'}")

    text = normalize_text(raw)
    if len(text.strip()) < 20:
        raise DocumentExtractionError(
            "No readable text was found in this document. If it is a scanned "
            "PDF, export a text-based PDF or upload a DOCX instead."
        )
    return text


def _extract_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            # Many resumes are "encrypted" only with an empty password.
            reader.decrypt("")
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:  # pypdf raises many exception types
        raise DocumentExtractionError(f"Could not read PDF: {exc}") from exc
    return "\n".join(pages)


def _extract_docx(path: Path) -> str:
    try:
        document = Document(str(path))
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read DOCX: {exc}") from exc

    parts: list[str] = [paragraph.text for paragraph in document.paragraphs]
    # Resumes often lay out dates/skills in tables; those are not paragraphs.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


_BULLET_CHARS = "•●▪◦‣·*-–—»"


def normalize_text(raw: str) -> str:
    """Tidy whitespace and unify bullet characters without losing line breaks."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\uf0b7", "•")

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        line = "".join(ch for ch in line if ch == "\t" or ch >= " ")
        line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------------------
# Resume parsing
# ---------------------------------------------------------------------------

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DATE_TOKEN = rf"(?:{_MONTH}\.?\s*,?\s*\d{{4}}|\d{{1,2}}/\d{{4}}|\d{{4}})"
DATE_RANGE_RE = re.compile(
    rf"({_DATE_TOKEN})\s*(?:-|–|—|to|until)\s*({_DATE_TOKEN}|present|current|now|ongoing)",
    re.IGNORECASE,
)

_ACHIEVEMENT_RE = re.compile(
    r"(\d+\s*%|\b(increase|increased|reduce|reduced|improve|improved|save|saved|"
    r"grew|grow|led|lead|delivered|won|achieved|cut|streamlined|automated|"
    r"launched|saved|exceeded)\b)",
    re.IGNORECASE,
)

_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": (
        "professional summary", "summary", "profile", "professional profile",
        "career summary", "objective", "career objective", "about me",
        "professional overview", "overview",
    ),
    "experience": (
        "professional experience", "work experience", "employment history",
        "experience", "work history", "employment", "career history",
        "professional background", "relevant experience",
    ),
    "education": ("education", "academic background", "education and training", "academics"),
    "skills": (
        "technical skills", "skills", "core competencies", "core skills",
        "technical proficiencies", "proficiencies", "software", "software skills",
        "tools", "tools and technologies", "technical expertise", "competencies",
        "areas of expertise", "skills summary",
    ),
    "certifications": (
        "certifications", "certificates", "certification", "licenses",
        "licenses and certifications", "certifications and training",
        "certifications & training", "credentials",
    ),
    "projects": ("projects", "key projects", "selected projects", "project experience"),
    "languages": ("languages",),
}

_COMPANY_SUFFIXES = (
    "inc", "inc.", "llc", "l.l.c.", "ltd", "ltd.", "corp", "corp.", "corporation",
    "company", "co", "co.", "group", "holdings", "technologies", "technology",
    "solutions", "services", "systems", "partners", "consulting", "manufacturing",
    "supply", "logistics", "labs", "laboratories", "bank", "university", "hospital",
    "agency", "studios", "media", "networks",
)

_REQUIREMENT_HEADINGS = {"responsibilities", "qualifications", "requirements"}


def parse_resume(text: str) -> dict[str, Any]:
    """Turn resume text into a structured dict the AI can cite later."""
    normalized = normalize_text(text)
    lines = normalized.split("\n")
    sections, preamble = _split_sections(lines)

    contact_lines = [line for line in preamble[:4] if line]
    name = contact_lines[0] if contact_lines else ""

    experience = _parse_experience(sections.get("experience", []))
    skills = _parse_skills(sections.get("skills", []))

    achievements: list[str] = []
    for entry in experience:
        achievements.extend(entry["achievements"])

    return {
        "name": name,
        "contact": contact_lines[1:],
        "summary": " ".join(line for line in sections.get("summary", []) if line).strip(),
        "experience": experience,
        "job_titles": [entry["title"] for entry in experience if entry["title"]],
        "employment_dates": [entry["dates"] for entry in experience if entry["dates"]],
        "achievements": achievements,
        "skills": skills,
        "education": _clean_block(sections.get("education", [])),
        "certifications": _clean_block(sections.get("certifications", [])),
        "projects": _clean_block(sections.get("projects", [])),
        "languages": _clean_block(sections.get("languages", [])),
        "sections": {key: "\n".join(value).strip() for key, value in sections.items()},
    }


def _split_sections(lines: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    sections: dict[str, list[str]] = {}
    preamble: list[str] = []
    current: str | None = None

    for line in lines:
        heading = _match_heading(line)
        if heading is not None:
            current = heading
            sections.setdefault(current, [])
            continue
        if current is None:
            if line:
                preamble.append(line)
        else:
            sections[current].append(line)
    return sections, preamble


def _match_heading(line: str) -> str | None:
    text = line.strip().strip(":").strip()
    if not text or len(text) > 60:
        return None

    lowered = re.sub(r"\s+", " ", text.lower())
    # Headings sometimes carry decoration like "EXPERIENCE ———".
    lowered = re.sub(r"[\-–—_=•|.]+$", "", lowered).strip()

    for key, aliases in _SECTION_ALIASES.items():
        if lowered in aliases:
            return key
    return None


def _parse_skills(lines: list[str]) -> list[str]:
    blob = "\n".join(lines)
    chunks = re.split(r"[,;|/\n·•]+", blob)
    skills: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        skill = chunk.strip().lstrip(_BULLET_CHARS).strip(" .:–—-")
        if not skill or len(skill) > 45 or len(skill.split()) > 6:
            continue
        key = skill.lower()
        if key in seen:
            continue
        seen.add(key)
        skills.append(skill)
    return skills


def _clean_block(lines: list[str]) -> list[str]:
    result: list[str] = []
    for line in lines:
        cleaned = line.strip().lstrip(_BULLET_CHARS).strip()
        if cleaned:
            result.append(cleaned)
    return result


def _parse_experience(lines: list[str]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    index = 0
    total = len(lines)

    while index < total:
        line = lines[index].strip()
        match = DATE_RANGE_RE.search(line)

        if match:
            header = line[: match.start()].strip(" ,|-–—:")
            if not header and index > 0:
                previous = lines[index - 1].strip()
                if previous and not previous.startswith(tuple(_BULLET_CHARS)):
                    header = previous
            if not header and index + 1 < total:
                following = lines[index + 1].strip()
                if following and not DATE_RANGE_RE.search(following) and len(following) < 80:
                    header = following
                    index += 1

            title, company = _split_title_company(header)
            entries.append(
                {
                    "title": title,
                    "company": company,
                    "dates": match.group(0).strip(),
                    "bullets": [],
                    "responsibilities": [],
                    "achievements": [],
                }
            )
        elif line and entries:
            entry = entries[-1]
            text = line.lstrip(_BULLET_CHARS).strip()
            if text and len(text) > 3:
                entry["bullets"].append(text)
                if _ACHIEVEMENT_RE.search(text):
                    entry["achievements"].append(text)
                else:
                    entry["responsibilities"].append(text)
        index += 1

    return entries


def _split_title_company(header: str) -> tuple[str, str]:
    if not header:
        return "", ""

    for separator in (" | ", " at ", " – ", " — ", " - ", " @ "):
        if separator in header:
            left, _, right = header.partition(separator)
            left, right = left.strip(), right.strip()
            if _looks_like_company(left) and not _looks_like_company(right):
                return right, left
            return left, right

    if "," in header:
        left, _, right = header.partition(",")
        if _looks_like_company(right) and not _looks_like_company(left):
            return left.strip(), right.strip()

    return header.strip(), ""


def _looks_like_company(text: str) -> bool:
    lowered = text.lower().strip()
    return any(lowered == suffix or lowered.endswith(" " + suffix) for suffix in _COMPANY_SUFFIXES)
