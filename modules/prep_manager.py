"""
Interview preparation plans.

A plan pairs one resume with one job description and stores STAR notes
(Situation, Task, Action, Result) for the questions that matter.

Why pair them: the same question ("tell me about a SQL project") has a different
best answer depending on which resume version and which job you are going for.
The plan keeps that pairing explicit, and the notes are yours - the app never
invents experience for you.

Storage
-------
``preparations`` holds one row per plan; STAR notes live as a JSON object keyed
by the exact question text in ``notes_json``:

    {"How do you measure data quality?": {"situation": "...", "task": "...",
                                          "action": "...", "result": "..."}}

Using the question text as the key means the notes survive a job re-analysis as
long as the question itself does not change.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from database.db import get_connection, init_db
from modules.job_manager import generate_questions

STAR_FIELDS = ("situation", "task", "action", "result")

_EMPTY_NOTE = {field: "" for field in STAR_FIELDS}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PrepManager:
    """Create, edit and delete interview preparation plans."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            config.ensure_directories()
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        init_db(self.db_path)

    # -- create ------------------------------------------------------------
    def create_plan(
        self,
        name: str,
        resume_id: int | None = None,
        job_id: int | None = None,
    ) -> dict[str, Any]:
        cleaned = (name or "").strip()
        if not cleaned:
            raise ValueError("Preparation plan name is required.")
        self._check_links(resume_id, job_id)

        now = _now()
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO preparations (name, resume_id, job_id, notes_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (cleaned, resume_id, job_id, "{}", now, now),
            )
            plan_id = int(cursor.lastrowid)
        return self.get_plan(plan_id)

    # -- read --------------------------------------------------------------
    def list_plans(self) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT p.id, p.name, p.resume_id, p.job_id, p.notes_json, "
                "p.created_at, p.updated_at, r.name AS resume_name, "
                "j.title AS job_title, j.company AS job_company "
                "FROM preparations p "
                "LEFT JOIN resumes r ON r.id = p.resume_id "
                "LEFT JOIN jobs j ON j.id = p.job_id "
                "ORDER BY p.id DESC"
            ).fetchall()

        plans: list[dict[str, Any]] = []
        for row in rows:
            plan = dict(row)
            notes = json.loads(plan.pop("notes_json") or "{}")
            plan["note_count"] = sum(1 for note in notes.values() if _has_content(note))
            plans.append(plan)
        return plans

    def get_plan(self, plan_id: int) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT p.*, r.name AS resume_name, j.title AS job_title, "
                "j.company AS job_company FROM preparations p "
                "LEFT JOIN resumes r ON r.id = p.resume_id "
                "LEFT JOIN jobs j ON j.id = p.job_id WHERE p.id = ?",
                (plan_id,),
            ).fetchone()
        if row is None:
            return None
        plan = dict(row)
        plan["notes"] = json.loads(plan.pop("notes_json") or "{}")
        return plan

    def questions_for_plan(self, plan_id: int) -> list[dict[str, str]]:
        """The question bank for a plan.

        If the plan is linked to a job description we use that job's generated
        questions. Without a job we fall back to a generic starter set, so a
        plan is still usable before a JD exists.
        """
        plan = self.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")

        questions: list[dict[str, str]] = []
        job_title = plan["name"]
        if plan.get("job_id"):
            with get_connection(self.db_path) as conn:
                row = conn.execute(
                    "SELECT title, questions_json FROM jobs WHERE id = ?",
                    (plan["job_id"],),
                ).fetchone()
            if row is not None:
                questions = json.loads(row["questions_json"] or "[]")
                job_title = row["title"]

        if not questions:
            questions = generate_questions({}, job_title=job_title)
        return questions

    def star_note(self, plan_id: int, question: str) -> dict[str, str]:
        """The STAR note for one question (empty fields if none saved yet)."""
        plan = self.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")
        stored = plan["notes"].get(question) or {}
        return {field: str(stored.get(field, "")) for field in STAR_FIELDS}

    def progress(self, plan_id: int) -> tuple[int, int]:
        """(answered questions, total questions) for the plan."""
        plan = self.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")
        questions = self.questions_for_plan(plan_id)
        answered = sum(
            1
            for item in questions
            if _has_content(plan["notes"].get(item["question"]))
        )
        return answered, len(questions)

    # -- update ------------------------------------------------------------
    def update_plan(
        self,
        plan_id: int,
        name: str | None = None,
        resume_id: int | None = None,
        job_id: int | None = None,
        clear_resume: bool = False,
        clear_job: bool = False,
    ) -> dict[str, Any]:
        assignments: list[str] = []
        params: list[Any] = []

        if name is not None:
            cleaned = name.strip()
            if not cleaned:
                raise ValueError("Preparation plan name is required.")
            assignments.append("name = ?")
            params.append(cleaned)

        if clear_resume:
            assignments.append("resume_id = NULL")
        elif resume_id is not None:
            self._check_links(resume_id, None)
            assignments.append("resume_id = ?")
            params.append(resume_id)

        if clear_job:
            assignments.append("job_id = NULL")
        elif job_id is not None:
            self._check_links(None, job_id)
            assignments.append("job_id = ?")
            params.append(job_id)

        if not assignments:
            return self.get_plan(plan_id)

        assignments.append("updated_at = ?")
        params.append(_now())
        params.append(plan_id)

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                f"UPDATE preparations SET {', '.join(assignments)} WHERE id = ?",
                tuple(params),
            )
        if cursor.rowcount == 0:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")
        return self.get_plan(plan_id)

    def save_star_note(
        self,
        plan_id: int,
        question: str,
        situation: str = "",
        task: str = "",
        action: str = "",
        result: str = "",
    ) -> dict[str, str]:
        """Save (or replace) the STAR note for one question of a plan."""
        question_text = (question or "").strip()
        if not question_text:
            raise ValueError("A question is required to save a note.")

        plan = self.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")

        note = {
            "situation": (situation or "").strip(),
            "task": (task or "").strip(),
            "action": (action or "").strip(),
            "result": (result or "").strip(),
        }
        notes = plan["notes"]
        if _has_content(note):
            notes[question_text] = note
        else:
            notes.pop(question_text, None)

        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE preparations SET notes_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(notes), _now(), plan_id),
            )
        return note

    def clear_star_note(self, plan_id: int, question: str) -> None:
        plan = self.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")
        notes = plan["notes"]
        if question not in notes:
            return
        del notes[question]
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE preparations SET notes_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(notes), _now(), plan_id),
            )

    # -- delete ------------------------------------------------------------
    def delete_plan(self, plan_id: int) -> None:
        with get_connection(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM preparations WHERE id = ?", (plan_id,))
        if cursor.rowcount == 0:
            raise ValueError(f"Preparation plan {plan_id} does not exist.")

    # -- internals ---------------------------------------------------------
    def _check_links(self, resume_id: int | None, job_id: int | None) -> None:
        if resume_id is not None:
            with get_connection(self.db_path) as conn:
                row = conn.execute("SELECT 1 FROM resumes WHERE id = ?", (resume_id,)).fetchone()
            if row is None:
                raise ValueError(f"Resume profile {resume_id} does not exist.")
        if job_id is not None:
            with get_connection(self.db_path) as conn:
                row = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"Job profile {job_id} does not exist.")


def _has_content(note: dict[str, Any] | None) -> bool:
    if not note:
        return False
    return any(str(note.get(field, "")).strip() for field in STAR_FIELDS)
