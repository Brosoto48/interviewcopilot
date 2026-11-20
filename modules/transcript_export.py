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