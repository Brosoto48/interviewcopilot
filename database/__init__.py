"""SQLite persistence layer for InterviewCopilot."""

from database.db import get_connection, get_setting, init_db, set_setting

__all__ = ["get_connection", "init_db", "get_setting", "set_setting"]
