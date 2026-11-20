from pathlib import Path

import pytest

from modules.resume_manager import ResumeManager


@pytest.fixture
def manager(tmp_path: Path) -> ResumeManager:
    return ResumeManager(
        db_path=tmp_path / "test.db",
        storage_dir=tmp_path / "documents" / "resumes",
    )


def test_add_and_read_resume(manager: ResumeManager, resume_docx: Path) -> None:
    profile = manager.add_resume("Data Analyst Resume", resume_docx)

    assert profile["id"] > 0
    assert profile["name"] == "Data Analyst Resume"
    assert profile["file_type"] == "docx"
    assert "JANE A. DOE" in profile["text"]
    assert profile["parsed"]["job_titles"] == ["Data Analyst", "Master Data Specialist"]
    assert profile["is_active"] is True  # first profile becomes active

    stored = manager.resume_path(profile["id"])
    assert stored.is_file()
    assert stored.parent == manager.storage_dir
    assert stored.read_bytes() == resume_docx.read_bytes()


def test_pdf_upload_works(manager: ResumeManager, resume_pdf: Path) -> None:
    profile = manager.add_resume("PDF Resume", resume_pdf)
    assert profile["file_type"] == "pdf"
    assert "SQL" in profile["parsed"]["skills"]


def test_multiple_profiles_and_active_switch(
    manager: ResumeManager, resume_docx: Path, resume_pdf: Path
) -> None:
    first = manager.add_resume("Primary", resume_docx)
    second = manager.add_resume("Secondary", resume_pdf)

    assert [r["name"] for r in manager.list_resumes()] == ["Primary", "Secondary"]
    assert manager.get_active_resume()["id"] == first["id"]

    manager.set_active_resume(second["id"])
    assert manager.get_active_resume()["id"] == second["id"]
    assert manager.get_resume(first["id"])["is_active"] is False


def test_duplicate_names_are_rejected(
    manager: ResumeManager, resume_docx: Path, resume_pdf: Path
) -> None:
    manager.add_resume("Same Name", resume_docx)
    with pytest.raises(ValueError):
        manager.add_resume("same name", resume_pdf)


def test_invalid_uploads_rejected(
    manager: ResumeManager, resume_docx: Path, tmp_path: Path
) -> None:
    bad = tmp_path / "resume.rtf"
    bad.write_text("not supported", encoding="utf-8")
    with pytest.raises(ValueError):
        manager.add_resume("Bad", bad)

    with pytest.raises(FileNotFoundError):
        manager.add_resume("Missing", tmp_path / "missing.pdf")

    with pytest.raises(ValueError):
        manager.add_resume("   ", resume_docx)


def test_preview_truncates(manager: ResumeManager, resume_docx: Path) -> None:
    profile = manager.add_resume("Preview", resume_docx)
    assert len(manager.preview(profile["id"], max_chars=50)) <= 60


def test_replace_keeps_profile_but_swaps_file(
    manager: ResumeManager, resume_docx: Path, resume_pdf: Path
) -> None:
    profile = manager.add_resume("Swappable", resume_docx)
    old_path = manager.resume_path(profile["id"])

    updated = manager.replace_resume_file(profile["id"], resume_pdf)

    assert updated["id"] == profile["id"]
    assert updated["name"] == "Swappable"
    assert updated["file_type"] == "pdf"
    assert manager.resume_path(profile["id"]) != old_path
    assert not old_path.exists()


def test_rename(manager: ResumeManager, resume_docx: Path) -> None:
    profile = manager.add_resume("Old Name", resume_docx)
    renamed = manager.rename_resume(profile["id"], "New Name")
    assert renamed["name"] == "New Name"


def test_delete_removes_row_and_file(
    manager: ResumeManager, resume_docx: Path, resume_pdf: Path
) -> None:
    first = manager.add_resume("First", resume_docx)
    second = manager.add_resume("Second", resume_pdf)
    first_path = manager.resume_path(first["id"])

    manager.set_active_resume(first["id"])
    manager.delete_resume(first["id"])

    assert manager.get_resume(first["id"]) is None
    assert not first_path.exists()
    # Deleting the active profile promotes another one.
    assert manager.get_active_resume()["id"] == second["id"]

    with pytest.raises(ValueError):
        manager.delete_resume(first["id"])
