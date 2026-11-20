"""Shared test fixtures: real DOCX and PDF files built on the fly."""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document


SAMPLE_RESUME_LINES = [
    "JANE A. DOE",
    "jane.doe@example.com | (555) 123-4567 | Austin, TX",
    "",
    "PROFESSIONAL SUMMARY",
    "Detail-oriented data professional with 6 years of experience in data analysis,",
    "reporting, and master data management.",
    "",
    "TECHNICAL SKILLS",
    "Excel, SQL, Power BI, Python, Tableau, Visio",
    "",
    "PROFESSIONAL EXPERIENCE",
    "Data Analyst | Acme Manufacturing",
    "Jan 2021 - Present",
    "- Build monthly Excel dashboards for 12 plants.",
    "- Wrote SQL queries against the ERP database to validate records.",
    "- Reduced reporting time by 30 percent.",
    "",
    "Master Data Specialist - Northwind Supply",
    "Mar 2018 - Dec 2020",
    "- Maintained customer master records in SAP.",
    "- Improved data quality score from 82% to 96%.",
    "",
    "EDUCATION",
    "BS, Information Systems - University of Texas at Austin, 2017",
    "",
    "CERTIFICATIONS",
    "Microsoft Certified: Data Analyst Associate",
]


def build_docx(path: Path, lines: list[str]) -> Path:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    document.save(str(path))
    return path


def build_pdf(path: Path, lines: list[str]) -> Path:
    """Write a tiny, valid, text-based PDF without extra dependencies."""
    content = ["BT", "/F1 11 Tf", "60 760 Td", "15 TL"]
    for line in lines:
        escaped = line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        content.append(f"({escaped}) Tj")
        content.append("T*")
    content.append("ET")
    stream = "\n".join(content).encode("latin-1", "replace")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_position = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    ).encode()

    path.write_bytes(bytes(out))
    return path


@pytest.fixture
def resume_docx(tmp_path: Path) -> Path:
    return build_docx(tmp_path / "jane_doe_resume.docx", SAMPLE_RESUME_LINES)


@pytest.fixture
def resume_pdf(tmp_path: Path) -> Path:
    return build_pdf(tmp_path / "jane_doe_resume.pdf", SAMPLE_RESUME_LINES)


@pytest.fixture
def sample_resume_text() -> str:
    return "\n".join(SAMPLE_RESUME_LINES)


@pytest.fixture
def job_text() -> str:
    return """
    Data Analyst
    Northwind Supply - Austin, TX

    About the Role
    We are looking for a Data Analyst to support our supply chain reporting team.

    Responsibilities
    - Build and maintain Excel reports and dashboards for leadership.
    - Write complex SQL queries to extract data from the ERP system.
    - Analyze master data and resolve data quality issues.
    - Partner with stakeholders to define KPIs and reporting requirements.
    - Document data definitions and validation rules.

    Qualifications
    - Bachelor's degree in Information Systems, Statistics, or a related field.
    - 3+ years of experience in data analysis or reporting.
    - Advanced Excel skills including pivot tables and VLOOKUP.
    - Proficiency in SQL and experience with Power BI.
    - Strong communication and attention to detail.
    """
