"""
Interview history.

Every interview you attend is logged here: when it was, for which job, at which
stage, how it went and what you want to remember for next time.

Dates are stored as plain ``YYYY-MM-DD`` text - easy to read in the database,
easy to sort in SQL, and no time-zone confusion for something that is just a
calendar day.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from database.db import get_connection, init_db

OUTCOMES = (
    "scheduled",
    "completed",
    "no response",
    "offer",
    "rejected",
    "withdrawn",
)

STAGE_SUGGESTIONS = (
    "Recruiter screen",
    "Hiring manager",
    "Technical",
    "Case study",
    "Panel",
    "Final",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HistoryManager:
    """Create, list, update and delete interview log entries."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            config.ensure_directories()
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        init_db(self.db_path)

    # -- create ------------------------------------------------------------
    def add_interview(
        self,
        title: str,
        company: str = "",
        interview_date: str = "",
        stage: str = "",
        outcome: str = "scheduled",
        notes: str = "",
        job_id: int | None = None,
        resume_id: int | None = None,
    ) -> dict[str, Any]:
        cleaned_title = (title or "").strip()
        if not cleaned_title:
            raise ValueError("Job title is required for an interview entry.")

        date_text = _validate_date(interview_date)
        outcome_text = _validate_outcome(outcome)
        self._check_links(job_id, resume_id)

        now = _now()
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO interviews (title, company, job_id, resume_id, "
                "interview_date, stage, outcome, notes, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cleaned_title,
                    (company or "").strip(),
                    job_id,
                    resume_id,
                    date_text,
                    (stage or "").strip(),
                    outcome_text,
                    notes or "",
                    now,
                    now,
                ),
            )
            interview_id = int(cursor.lastrowid)
        return self.get_interview(interview_id)

    # -- read --------------------------------------------------------------
    def list_interviews(self) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT i.id, i.title, i.company, i.job_id, i.resume_id, "
                "i.interview_date, i.stage, i.outcome, i.created_at, i.updated_at, "
                "j.title AS job_title, r.name AS resume_name "
                "FROM interviews i "
                "LEFT JOIN jobs j ON j.id = i.job_id "
                "LEFT JOIN resumes r ON r.id = i.resume_id "
                "ORDER BY (i.interview_date = '') ASC, i.interview_date DESC, i.id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_interview(self, interview_id: int) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT i.*, j.title AS job_title, r.name AS resume_name "
                "FROM interviews i "
                "LEFT JOIN jobs j ON j.id = i.job_id "
                "LEFT JOIN resumes r ON r.id = i.resume_id WHERE i.id = ?",
                (interview_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    # -- update ------------------------------------------------------------
    def update_interview(
        self,
        interview_id: int,
        title: str | None = None,
        company: str | None = None,
        interview_date: str | None = None,
        stage: str | None = None,
        outcome: str | None = None,
        notes: str | None = None,
        job_id: int | None = None,
        resume_id: int | None = None,
        clear_job: bool = False,
        clear_resume: bool = False,
    ) -> dict[str, Any]:
        assignments: list[str] = []
        params: list[Any] = []

        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ValueError("Job title cannot be empty.")
            assignments.append("title = ?")
            params.append(cleaned)
        if company is not None:
            assignments.append("company = ?")
            params.append(company.strip())
        if interview_date is not None:
            assignments.append("interview_date = ?")
            params.append(_validate_date(interview_date))
        if stage is not None:
            assignments.append("stage = ?")
            params.append(stage.strip())
        if outcome is not None:
            assignments.append("outcome = ?")
            params.append(_validate_outcome(outcome))
        if notes is not None:
            assignments.append("notes = ?")
            params.append(notes)

        if clear_job:
            assignments.append("job_id = NULL")
        elif job_id is not None:
            self._check_links(job_id, None)
            assignments.append("job_id = ?")
            params.append(job_id)

        if clear_resume:
            assignments.append("resume_id = NULL")
        elif resume_id is not None:
            self._check_links(None, resume_id)
            assignments.append("resume_id = ?")
            params.append(resume_id)

        if not assignments:
            return self.get_interview(interview_id)

        assignments.append("updated_at = ?")
        params.append(_now())
        params.append(interview_id)

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                f"UPDATE interviews SET {', '.join(assignments)} WHERE id = ?",
                tuple(params),
            )
        if cursor.rowcount == 0:
            raise ValueError(f"Interview entry {interview_id} does not exist.")
        return self.get_interview(interview_id)

    # -- delete ------------------------------------------------------------
    def delete_interview(self, interview_id: int) -> None:
        with get_connection(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM interviews WHERE id = ?", (interview_id,))
        if cursor.rowcount == 0:
            raise ValueError(f"Interview entry {interview_id} does not exist.")

    # -- internals ---------------------------------------------------------
    def _check_links(self, job_id: int | None, resume_id: int | None) -> None:
        if job_id is not None:
            with get_connection(self.db_path) as conn:
                row = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"Job profile {job_id} does not exist.")
        if resume_id is not None:
            with get_connection(self.db_path) as conn:
                row = conn.execute("SELECT 1 FROM resumes WHERE id = ?", (resume_id,)).fetchone()
            if row is None:
                raise ValueError(f"Resume profile {resume_id} does not exist.")


def _validate_date(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Date '{text}' is not valid. Use YYYY-MM-DD.") from exc
    return parsed.strftime("%Y-%m-%d")


def _validate_outcome(value: str) -> str:
    text = (value or "").strip().lower()
    if text not in OUTCOMES:
        allowed = ", ".join(OUTCOMES)
        raise ValueError(f"Unknown outcome '{value}'. Allowed: {allowed}")
    return text
