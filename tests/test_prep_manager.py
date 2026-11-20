"""Tests for preparation plans and their STAR notes."""

from __future__ import annotations

import pytest

from modules.history_manager import HistoryManager
from modules.job_manager import JobManager
from modules.prep_manager import PrepManager
from modules.resume_manager import ResumeManager


@pytest.fixture()
def managers(tmp_path):
    db_path = tmp_path / "prep.db"
    return {
        "prep": PrepManager(db_path=db_path),
        "resumes": ResumeManager(db_path=db_path, storage_dir=tmp_path / "resumes"),
        "jobs": JobManager(db_path=db_path, storage_dir=tmp_path / "jobs"),
        "history": HistoryManager(db_path=db_path),
    }


@pytest.fixture()
def linked_ids(managers, resume_docx, job_text):
    resume = managers["resumes"].add_resume("Prep Resume", resume_docx)
    job = managers["jobs"].add_job("Data Analyst", text=job_text, company="Northwind")
    return resume["id"], job["id"]


def test_plan_requires_name(managers):
    with pytest.raises(ValueError, match="name is required"):
        managers["prep"].create_plan("   ")


def test_create_plan_links_resume_and_job(managers, linked_ids):
    resume_id, job_id = linked_ids
    plan = managers["prep"].create_plan("Northwind round 1", resume_id, job_id)

    assert plan["name"] == "Northwind round 1"
    assert plan["resume_name"] == "Prep Resume"
    assert plan["job_title"] == "Data Analyst"
    assert plan["notes"] == {}

    listed = managers["prep"].list_plans()
    assert len(listed) == 1
    assert listed[0]["note_count"] == 0


def test_create_plan_rejects_unknown_links(managers):
    with pytest.raises(ValueError, match="Resume profile 999"):
        managers["prep"].create_plan("Bad", resume_id=999)
    with pytest.raises(ValueError, match="Job profile 999"):
        managers["prep"].create_plan("Bad", job_id=999)


def test_questions_come_from_linked_job(managers, linked_ids):
    _, job_id = linked_ids
    plan = managers["prep"].create_plan("With job", job_id=job_id)
    questions = managers["prep"].questions_for_plan(plan["id"])

    assert len(questions) >= 20
    assert all("question" in item and "category" in item for item in questions)


def test_questions_fall_back_to_generic_set(managers):
    plan = managers["prep"].create_plan("No job yet")
    questions = managers["prep"].questions_for_plan(plan["id"])

    assert len(questions) >= 8
    assert questions[0]["category"] == "Introduction"


def test_save_read_and_clear_star_note(managers):
    plan = managers["prep"].create_plan("Notes")
    # Notes are counted against the plan's own question bank.
    question = managers["prep"].questions_for_plan(plan["id"])[0]["question"]

    saved = managers["prep"].save_star_note(
        plan["id"], question,
        situation="Reporting was manual.",
        task="I owned the weekly sales pack.",
        action="Built a SQL view and scheduled refresh.",
        result="Cut reporting time from 2 days to 1 hour.",
    )
    assert saved["result"].startswith("Cut reporting")

    read_back = managers["prep"].star_note(plan["id"], question)
    assert read_back == saved
    assert managers["prep"].get_plan(plan["id"])["notes"][question] == saved

    answered, total = managers["prep"].progress(plan["id"])
    assert answered == 1
    assert total >= 8

    managers["prep"].clear_star_note(plan["id"], question)
    assert managers["prep"].star_note(plan["id"], question)["situation"] == ""
    assert managers["prep"].progress(plan["id"])[0] == 0


def test_blank_note_is_not_stored(managers):
    plan = managers["prep"].create_plan("Blank note")
    managers["prep"].save_star_note(plan["id"], "Question?", situation="  ", result="")
    assert managers["prep"].get_plan(plan["id"])["notes"] == {}

    with pytest.raises(ValueError, match="question is required"):
        managers["prep"].save_star_note(plan["id"], "   ")


def test_update_plan_links_and_clear(managers, linked_ids):
    resume_id, job_id = linked_ids
    plan = managers["prep"].create_plan("Edit me", resume_id, job_id)

    updated = managers["prep"].update_plan(plan["id"], name="Edited")
    assert updated["name"] == "Edited"
    assert updated["resume_id"] == resume_id

    cleared = managers["prep"].update_plan(plan["id"], clear_job=True, clear_resume=True)
    assert cleared["job_id"] is None
    assert cleared["resume_id"] is None

    with pytest.raises(ValueError, match="name is required"):
        managers["prep"].update_plan(plan["id"], name="  ")


def test_delete_plan(managers):
    plan = managers["prep"].create_plan("Delete me")
    managers["prep"].delete_plan(plan["id"])
    assert managers["prep"].get_plan(plan["id"]) is None
    assert managers["prep"].list_plans() == []

    with pytest.raises(ValueError, match="does not exist"):
        managers["prep"].delete_plan(plan["id"])


def test_duplicate_plan_names_are_allowed(managers):
    """Two plans for different jobs may share a friendly name."""
    first = managers["prep"].create_plan("Round 1")
    second = managers["prep"].create_plan("Round 1")
    assert first["id"] != second["id"]
    assert len(managers["prep"].list_plans()) == 2
