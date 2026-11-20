"""
SQLite connection helpers and schema.

Why SQLite: it is part of Python's standard library, needs no server, stores
everything in one local file, and survives application updates.

All tables are created with ``IF NOT EXISTS`` so running ``init_db`` on an
existing database is harmless and old data is never dropped.
"""

from __future__ import annotations

import contextlib
import sqlite3
from pathlib import Path
from typing import Iterator

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS resumes (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT    NOT NULL,
    source_file_name TEXT    NOT NULL,
    stored_name      TEXT    NOT NULL,
    file_type        TEXT    NOT NULL,
    file_size        INTEGER NOT NULL DEFAULT 0,
    text             TEXT    NOT NULL DEFAULT '',
    parsed_json      TEXT    NOT NULL DEFAULT '{}',
    created_at       TEXT    NOT NULL,
    updated_at       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    title          TEXT    NOT NULL,
    company        TEXT    NOT NULL DEFAULT '',
    resume_id      INTEGER REFERENCES resumes(id) ON DELETE SET NULL,
    source_file_name TEXT  NOT NULL DEFAULT '',
    stored_name    TEXT    NOT NULL DEFAULT '',
    file_type      TEXT    NOT NULL DEFAULT '',
    file_size      INTEGER NOT NULL DEFAULT 0,
    text           TEXT    NOT NULL DEFAULT '',
    analysis_json  TEXT    NOT NULL DEFAULT '{}',
    questions_json TEXT    NOT NULL DEFAULT '[]',
    created_at     TEXT    NOT NULL,
    updated_at     TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS preparations (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL,
    resume_id  INTEGER REFERENCES resumes(id) ON DELETE SET NULL,
    job_id     INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
    notes_json TEXT    NOT NULL DEFAULT '{}',
    created_at TEXT    NOT NULL,
    updated_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS interviews (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    title          TEXT    NOT NULL,
    company        TEXT    NOT NULL DEFAULT '',
    job_id         INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
    resume_id      INTEGER REFERENCES resumes(id) ON DELETE SET NULL,
    interview_date TEXT    NOT NULL DEFAULT '',
    stage          TEXT    NOT NULL DEFAULT '',
    outcome        TEXT    NOT NULL DEFAULT 'scheduled',
    notes          TEXT    NOT NULL DEFAULT '',
    created_at     TEXT    NOT NULL,
    updated_at     TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_resume_id ON jobs(resume_id);
CREATE INDEX IF NOT EXISTS idx_preparations_job_id ON preparations(job_id);
CREATE INDEX IF NOT EXISTS idx_interviews_job_id ON interviews(job_id);
"""


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a connection with row access by column name and foreign keys on."""
    path = Path(db_path) if db_path is not None else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextlib.contextmanager
def get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on error."""
    conn = connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create tables and seed default settings (idempotent)."""
    with get_connection(db_path) as conn:
        conn.executescript(_SCHEMA)
        conn.executemany(
            "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
            list(config.DEFAULT_SETTINGS.items()),
        )


def get_setting(key: str, default: str | None = None, db_path: str | Path | None = None) -> str | None:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row is not None else default


def set_setting(key: str, value: str, db_path: str | Path | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )
