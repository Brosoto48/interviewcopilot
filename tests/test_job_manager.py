from pathlib import Path

import pytest

from modules.job_manager import JobManager, analyze_job, generate_questions
from modules.resume_manager import ResumeManager


@pytest.fixture
def manager(tmp_path: Path) -> JobManager:
    return JobManager(
        db_path=tmp_path / "test.db",
        storage_dir=tmp_path / "documents" / "job_descriptions",
    )


def test_analyze_job_finds_skills_and_requirements(job_text: str) -> None:
    analysis = analyze_job(job_text)

    assert "Excel" in analysis["technical_skills"]
    assert "SQL" in analysis["technical_skills"]
    assert "Power BI" in analysis["technical_skills"]
    assert "Master Data Management" in analysis["technical_skills"]
    assert "Data Quality" in analysis["technical_skills"]

    assert "Communication" in analysis["soft_skills"]
    assert "Attention to Detail" in analysis["soft_skills"]

    assert any("Build and maintain Excel" in item for item in analysis["responsibilities"])
    assert any("Bachelor's degree" in item for item in analysis["qualifications"])
    assert analysis["keywords"]
    assert 0 < analysis["word_count"] < 500


def test_generate_questions_covers_expected_categories(job_text: str) -> None:
    analysis = analyze_job(job_text)
    questions = generate_questions(analysis, job_title="Data Analyst")

    categories = {question["category"] for question in questions}
    assert {"Introduction", "Excel", "SQL", "Data Analysis", "Behavioral"} <= categories
    assert any("STAR" not in q["question"] for q in questions)  # plain questions
    assert any("salary" in q["question"].lower() for q in questions)

    # Questions must be unique.
    texts = [q["question"] for q in questions]
    assert len(texts) == len(set(texts))


def test_add_job_from_file_and_link_resume(
    manager: JobManager, tmp_path: Path, job_text: str, resume_docx: Path
) -> None:
    job_file = tmp_path / "data_analyst.txt"
    job_file.write_text(job_text, encoding="utf-8")

    resume_manager = ResumeManager(
        db_path=manager.db_path, storage_dir=tmp_path / "documents" / "resumes"
    )
    resume = resume_manager.add_resume("Data Analyst Resume", resume_docx)

    job = manager.add_job(
        "Data Analyst", job_file, company="Northwind Supply", resume_id=resume["id"]
    )

    assert job["id"] > 0
    assert job["company"] == "Northwind Supply"
    assert job["resume_id"] == resume["id"]
    assert job["resume_name"] == "Data Analyst Resume"
    assert "SQL" in job["analysis"]["technical_skills"]
    assert len(job["questions"]) > 5
    stored_files = list(manager.storage_dir.glob("*.txt"))
    assert len(stored_files) == 1  # copied under a uuid name, not the original name

    listed = manager.list_jobs()
    assert len(listed) == 1
    assert listed[0]["title"] == "Data Analyst"


def test_add_job_from_pasted_text(manager: JobManager, job_text: str) -> None:
    job = manager.add_job("Data Analyst", text=job_text)
    assert job["source_file_name"] == ""
    assert job["text"].startswith("Data Analyst")
    assert job["analysis"]["technical_skills"]


def test_add_job_validation(manager: JobManager, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        manager.add_job("   ")

    with pytest.raises(ValueError):
        manager.add_job("Role")

    bad = tmp_path / "jd.rtf"
    bad.write_text("nope", encoding="utf-8")
    with pytest.raises(ValueError):
        manager.add_job("Role", bad)


def test_update_and_reanalyze(manager: JobManager, job_text: str) -> None:
    job = manager.add_job("Analyst", text=job_text)
    updated = manager.update_job(job["id"], title="Senior Analyst", company="Acme")
    assert updated["title"] == "Senior Analyst"
    assert updated["company"] == "Acme"

    refreshed = manager.reanalyze(job["id"])
    assert refreshed["analysis"]["technical_skills"]


def test_delete_job(manager: JobManager, job_text: str) -> None:
    job = manager.add_job("Temp Role", text=job_text)
    manager.delete_job(job["id"])
    assert manager.get_job(job["id"]) is None
    with pytest.raises(ValueError):
        manager.delete_job(job["id"])
