from pathlib import Path

import pytest

from modules.document_extractor import (
    DATE_RANGE_RE,
    DocumentExtractionError,
    extract_text,
    normalize_text,
    parse_resume,
)


def test_extracts_text_from_docx(resume_docx: Path) -> None:
    text = extract_text(resume_docx)
    assert "JANE A. DOE" in text
    assert "Master Data Specialist" in text
    assert "SQL" in text


def test_extracts_text_from_pdf(resume_pdf: Path) -> None:
    text = extract_text(resume_pdf)
    assert "JANE A. DOE" in text
    assert "PROFESSIONAL EXPERIENCE" in text
    assert "Reduced reporting time by 30 percent." in text


def test_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentExtractionError):
        extract_text(tmp_path / "nope.pdf")


def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "notes.rtf"
    path.write_text("hello world", encoding="utf-8")
    with pytest.raises(DocumentExtractionError):
        extract_text(path)


def test_rejects_legacy_doc(tmp_path: Path) -> None:
    path = tmp_path / "old.doc"
    path.write_bytes(b"\xd0\xcf\x11\xe0fake")
    with pytest.raises(DocumentExtractionError) as error:
        extract_text(path)
    assert ".docx" in str(error.value)


def test_rejects_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "blank.txt"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(DocumentExtractionError):
        extract_text(path)


def test_normalize_text_collapses_noise() -> None:
    raw = "Line one  \r\n\r\n\r\n\r\nLine   two\u00a0here\n"
    assert normalize_text(raw) == "Line one\n\nLine two here"


def test_date_range_regex_matches_common_formats() -> None:
    for value in ("Jan 2021 - Present", "2019 – 2021", "03/2018 to Dec 2020"):
        assert DATE_RANGE_RE.search(value) is not None


def test_parse_resume_structure(sample_resume_text: str) -> None:
    parsed = parse_resume(sample_resume_text)

    assert parsed["name"] == "JANE A. DOE"
    assert "Detail-oriented data professional" in parsed["summary"]

    assert len(parsed["experience"]) == 2
    first, second = parsed["experience"]
    assert first["title"] == "Data Analyst"
    assert first["company"] == "Acme Manufacturing"
    assert first["dates"] == "Jan 2021 - Present"
    assert "Reduced reporting time by 30 percent." in first["achievements"]

    assert second["title"] == "Master Data Specialist"
    assert second["company"] == "Northwind Supply"
    assert second["dates"] == "Mar 2018 - Dec 2020"

    assert "Excel" in parsed["skills"]
    assert "SQL" in parsed["skills"]
    assert "Power BI" in parsed["skills"]

    assert any("University of Texas" in line for line in parsed["education"])
    assert any("Microsoft Certified" in line for line in parsed["certifications"])

    assert parsed["job_titles"] == ["Data Analyst", "Master Data Specialist"]
    assert len(parsed["employment_dates"]) == 2


def test_parse_resume_without_sections_does_not_crash() -> None:
    parsed = parse_resume("Just a plain sentence with no resume sections at all.")
    assert parsed["experience"] == []
    assert parsed["skills"] == []
    assert parsed["summary"] == ""
