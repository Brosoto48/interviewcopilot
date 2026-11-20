"""Tests for the interview history manager."""

from __future__ import annotations

import pytest

from modules.history_manager import OUTCOMES, HistoryManager
from modules.job_manager import JobManager
from modules.resume_manager import ResumeManager


@pytest.fixture()
def history(tmp_path):
    return HistoryManager(db_path=tmp_path / "history.db")


def test_add_requires_title(history):
    with pytest.raises(ValueError, match="title is required"):
        history.add_interview("   ")


def test_add_and_read_interview(history):
    entry = history.add_interview(
        "Master Data Analyst",
        company="Northwind Supply",
        interview_date="2026-03-12",
        stage="Technical",
        outcome="completed",
        notes="Panel asked about duplicate vendor records.",
    )

    assert entry["id"] > 0
    assert entry["company"] == "Northwind Supply"
    assert entry["interview_date"] == "2026-03-12"
    assert entry["outcome"] == "completed"
    assert history.get_interview(entry["id"])["notes"].startswith("Panel asked")


def test_list_orders_newest_first_and_empty_dates_last(history):
    history.add_interview("Old", interview_date="2026-01-05")
    history.add_interview("New", interview_date="2026-05-20")
    history.add_interview("Undated")

    titles = [item["title"] for item in history.list_interviews()]
    assert titles == ["New", "Old", "Undated"]


def test_invalid_outcome_and_date_are_rejected(history):
    with pytest.raises(ValueError, match="Unknown outcome"):
        history.add_interview("Role", outcome="maybe")

    with pytest.raises(ValueError, match="not valid"):
        history.add_interview("Role", interview_date="12/03/2026")

    with pytest.raises(ValueError, match="Unknown outcome"):
        history.update_interview(
            history.add_interview("Role")["id"], outcome="hired"
        )


def test_update_interview(history):
    entry = history.add_interview("Data Analyst", outcome="scheduled")

    updated = history.update_interview(
        entry["id"],
        outcome="offer",
        stage="Final",
        notes="Offer expected next week.",
        interview_date="2026-04-01",
    )
    assert updated["outcome"] == "offer"
    assert updated["stage"] == "Final"
    assert updated["interview_date"] == "2026-04-01"

    renamed = history.update_interview(entry["id"], title="Senior Data Analyst")
    assert renamed["title"] == "Senior Data Analyst"
    assert renamed["outcome"] == "offer"

    with pytest.raises(ValueError, match="title cannot be empty"):
        history.update_interview(entry["id"], title="   ")

    assert set(OUTCOMES) >= {"offer", "rejected", "scheduled"}


def test_delete_interview(history):
    entry = history.add_interview("Delete me")
    history.delete_interview(entry["id"])

    assert history.get_interview(entry["id"]) is None
    assert history.list_interviews() == []
    with pytest.raises(ValueError, match="does not exist"):
        history.delete_interview(entry["id"])


def test_interview_links_job_and_resume(tmp_path, resume_docx, job_text):
    db_path = tmp_path / "linked.db"
    history = HistoryManager(db_path=db_path)
    resume = ResumeManager(db_path=db_path, storage_dir=tmp_path / "r").add_resume(
        "Linked", resume_docx
    )
    job = JobManager(db_path=db_path, storage_dir=tmp_path / "j").add_job(
        "Data Analyst", text=job_text
    )

    entry = history.add_interview("Data Analyst", job_id=job["id"], resume_id=resume["id"])
    assert entry["job_title"] == "Data Analyst"
    assert entry["resume_name"] == "Linked"

    relinked = history.update_interview(entry["id"], clear_job=True, clear_resume=True)
    assert relinked["job_id"] is None
    assert relinked["resume_id"] is None

    with pytest.raises(ValueError, match="Job profile 999"):
        history.add_interview("Bad link", job_id=999)
