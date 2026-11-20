"""
Resume profiles: upload PDF/DOCX, extract and parse text, store locally,
switch between multiple profiles, replace and delete.

Files are copied into the app data folder (never referenced from wherever the
user picked them), so deleting or moving the original does not break a profile.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from database.db import get_connection, get_setting, init_db, set_setting
from modules.document_extractor import (
    DocumentExtractionError,
    extract_text,
    parse_resume,
)

ACTIVE_RESUME_KEY = "active_resume_id"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ResumeManager:
    """Create, list, select, replace and delete resume profiles."""

    def __init__(self, db_path: str | Path | None = None, storage_dir: str | Path | None = None):
        if db_path is None or storage_dir is None:
            config.ensure_directories()

        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        self.storage_dir = Path(storage_dir) if storage_dir is not None else config.RESUME_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path)

    # -- create ------------------------------------------------------------
    def add_resume(self, name: str, source_path: str | Path) -> dict[str, Any]:
        """Import a resume file and return the stored profile."""
        profile_name = (name or "").strip()
        if not profile_name:
            raise ValueError("Resume profile name is required.")

        source = self._validate_source(source_path, config.SUPPORTED_RESUME_EXTENSIONS)
        self._check_name_conflict(profile_name)

        text = extract_text(source)
        parsed = parse_resume(text)

        stored_name = f"{uuid.uuid4().hex}{source.suffix.lower()}"
        destination = self.storage_dir / stored_name

        try:
            shutil.copy2(source, destination)
            now = _now()
            with get_connection(self.db_path) as conn:
                cursor = conn.execute(
                    "INSERT INTO resumes (name, source_file_name, stored_name, file_type, "
                    "file_size, text, parsed_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        profile_name,
                        source.name,
                        stored_name,
                        source.suffix.lower().lstrip("."),
                        destination.stat().st_size,
                        text,
                        json.dumps(parsed),
                        now,
                        now,
                    ),
                )
                resume_id = int(cursor.lastrowid)
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        # First profile becomes the active one automatically.
        if self.get_active_resume() is None:
            self.set_active_resume(resume_id)

        return self.get_resume(resume_id)

    # -- read --------------------------------------------------------------
    def list_resumes(self) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT id, name, source_file_name, file_type, file_size, "
                "created_at, updated_at FROM resumes ORDER BY id"
            ).fetchall()
        active_id = self.get_active_resume_id()
        return [self._to_summary(dict(row), active_id) for row in rows]

    def get_resume(self, resume_id: int) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM resumes WHERE id = ?", (resume_id,)).fetchone()
        if row is None:
            return None
        profile = dict(row)
        profile.pop("stored_name", None)  # internal detail
        profile["parsed"] = json.loads(profile.pop("parsed_json") or "{}")
        profile["is_active"] = profile["id"] == self.get_active_resume_id()
        return profile

    def get_active_resume(self) -> dict[str, Any] | None:
        active_id = self.get_active_resume_id()
        return self.get_resume(active_id) if active_id else None

    def get_active_resume_id(self) -> int | None:
        value = get_setting(ACTIVE_RESUME_KEY, db_path=self.db_path)
        try:
            return int(value) if value else None
        except (TypeError, ValueError):
            return None

    def preview(self, resume_id: int, max_chars: int = 4000) -> str:
        profile = self.get_resume(resume_id)
        if profile is None:
            raise ValueError(f"Resume profile {resume_id} does not exist.")
        text = profile["text"]
        return text if len(text) <= max_chars else text[:max_chars].rstrip() + "\n[...]"

    def resume_path(self, resume_id: int) -> Path:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT stored_name FROM resumes WHERE id = ?", (resume_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Resume profile {resume_id} does not exist.")
        return self.storage_dir / row["stored_name"]

    # -- update ------------------------------------------------------------
    def set_active_resume(self, resume_id: int) -> None:
        with get_connection(self.db_path) as conn:
            exists = conn.execute("SELECT 1 FROM resumes WHERE id = ?", (resume_id,)).fetchone()
        if exists is None:
            raise ValueError(f"Resume profile {resume_id} does not exist.")
        set_setting(ACTIVE_RESUME_KEY, str(resume_id), db_path=self.db_path)

    def rename_resume(self, resume_id: int, new_name: str) -> dict[str, Any]:
        name = (new_name or "").strip()
        if not name:
            raise ValueError("Resume profile name is required.")
        self._check_name_conflict(name, exclude_id=resume_id)
        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE resumes SET name = ?, updated_at = ? WHERE id = ?",
                (name, _now(), resume_id),
            )
        if cursor.rowcount == 0:
            raise ValueError(f"Resume profile {resume_id} does not exist.")
        return self.get_resume(resume_id)

    def replace_resume_file(self, resume_id: int, source_path: str | Path) -> dict[str, Any]:
        """Swap the document behind an existing profile (keeps its name and id)."""
        source = self._validate_source(source_path, config.SUPPORTED_RESUME_EXTENSIONS)
        text = extract_text(source)
        parsed = parse_resume(text)

        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT stored_name FROM resumes WHERE id = ?", (resume_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Resume profile {resume_id} does not exist.")
        old_file = self.storage_dir / row["stored_name"]

        stored_name = f"{uuid.uuid4().hex}{source.suffix.lower()}"
        destination = self.storage_dir / stored_name
        shutil.copy2(source, destination)

        try:
            with get_connection(self.db_path) as conn:
                conn.execute(
                    "UPDATE resumes SET source_file_name = ?, stored_name = ?, file_type = ?, "
                    "file_size = ?, text = ?, parsed_json = ?, updated_at = ? WHERE id = ?",
                    (
                        source.name,
                        stored_name,
                        source.suffix.lower().lstrip("."),
                        destination.stat().st_size,
                        text,
                        json.dumps(parsed),
                        _now(),
                        resume_id,
                    ),
                )
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        old_file.unlink(missing_ok=True)
        return self.get_resume(resume_id)

    # -- delete ------------------------------------------------------------
    def delete_resume(self, resume_id: int) -> None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT stored_name FROM resumes WHERE id = ?", (resume_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Resume profile {resume_id} does not exist.")
            conn.execute("DELETE FROM resumes WHERE id = ?", (resume_id,))

        (self.storage_dir / row["stored_name"]).unlink(missing_ok=True)

        if self.get_active_resume_id() == resume_id:
            set_setting(ACTIVE_RESUME_KEY, "", db_path=self.db_path)
            with get_connection(self.db_path) as conn:
                next_row = conn.execute("SELECT id FROM resumes ORDER BY id LIMIT 1").fetchone()
            if next_row is not None:
                self.set_active_resume(int(next_row["id"]))

    # -- internals ---------------------------------------------------------
    def _validate_source(self, source_path: str | Path, allowed: set[str]) -> Path:
        source = Path(source_path)
        if not source.is_file():
            raise FileNotFoundError(f"File not found: {source}")
        if source.suffix.lower() not in allowed:
            allowed_text = ", ".join(sorted(allowed))
            raise ValueError(f"Unsupported file type '{source.suffix}'. Allowed: {allowed_text}")
        if source.stat().st_size > config.MAX_UPLOAD_BYTES:
            raise ValueError("File is larger than the 20 MB limit.")
        if source.stat().st_size == 0:
            raise ValueError("File is empty.")
        return source

    def _check_name_conflict(self, name: str, exclude_id: int | None = None) -> None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT id FROM resumes WHERE lower(name) = lower(?)", (name,)
            ).fetchone()
        if row is not None and int(row["id"]) != exclude_id:
            raise ValueError(f"A resume profile named '{name}' already exists.")

    @staticmethod
    def _to_summary(row: dict[str, Any], active_id: int | None) -> dict[str, Any]:
        row["is_active"] = row["id"] == active_id
        return row
