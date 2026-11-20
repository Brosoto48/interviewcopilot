"""
Export the live transcript to a file the user can keep.

Two formats, both produced locally: plain text (`.txt`) and Word (`.docx`).
The DOCX writer uses `python-docx`, which the app already needs for reading
resumes, so no new dependency is added.
"""

from __future__ import annotations

from pathlib import Path


def transcript_lines(session) -> list[str]:  # noqa: ANN001 - LiveSession
    """Readable lines such as ``[01:23] Interviewer: how do you ...``."""
    lines: list[str] = []
    for line in getattr(session, "lines", []):
        render = getattr(line, "render", None)
        if callable(render):
            lines.append(str(render()))
        else:  # pragma: no cover - defensive
            lines.append(str(line))
    return lines


def to_text(lines, header: str | None = None) -> str:
    body = "\n".join(line for line in lines if str(line).strip())
    if header:
        return f"{header}\n{'=' * len(header)}\n\n{body}".rstrip() + "\n"
    return body.rstrip() + "\n" if body else ""


def write_txt(path: str | Path, lines, header: str | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(to_text(lines, header), encoding="utf-8")
    return target


def write_docx(
    path: str | Path,
    lines,
    header: str | None = None,
    questions=None,
) -> Path:
    """Write the transcript (and optionally the detected questions) to DOCX."""
    from docx import Document

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    document = Document()
    document.add_heading(header or "Interview transcript", level=1)

    for line in lines:
        text = str(line).strip()
        if text:
            document.add_paragraph(text)

    question_texts = [
        str(item.get("question", "")).strip()
        for item in (questions or [])
        if str(item.get("question", "")).strip()
    ]
    if question_texts:
        document.add_heading("Questions detected", level=2)
        for question in question_texts:
            document.add_paragraph(question, style="List Bullet")

    document.save(str(target))
    return target


def export(path: str | Path, session, title: str | None = None) -> Path:
    """Write the session transcript using the extension of ``path``."""
    target = Path(path)
    lines = transcript_lines(session)
    questions = getattr(session, "questions", [])
    if target.suffix.lower() in (".docx", ".doc"):
        return write_docx(target, lines, header=title, questions=questions)
    return write_txt(target, lines, header=title)
