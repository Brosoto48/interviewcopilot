"""Tests for local TF-IDF retrieval over resume/job text."""

from __future__ import annotations

from modules.retrieval import Chunk, Retriever, chunk_text, tokenize

RESUME = """Data Analyst with 6 years in manufacturing reporting.

Skills: Excel, SQL, Power BI, Python, Tableau.

Experience
Data Analyst - Acme Manufacturing (2019 - 2024)
- Built SQL views and Power BI dashboards for weekly sales reporting.
- Automated a manual report, cutting preparation from two days to one hour.
- Cleaned duplicate vendor records and introduced validation rules.

Education
BSc in Statistics.
"""

JOB = """We are hiring a Master Data Analyst.

Responsibilities
- Maintain master data quality across the ERP.
- Build dashboards and reports for supply chain stakeholders.

Requirements
- Strong SQL and Excel skills.
- Experience with data quality and validation rules.
"""


def test_tokenize_drops_stopwords_and_short_words():
    tokens = tokenize("The SQL and Excel for your team")
    assert "sql" in tokens
    assert "excel" in tokens
    assert "the" not in tokens
    assert "and" not in tokens


def test_chunk_text_splits_long_input():
    text = "\n".join(f"Line {index} with enough words to matter" for index in range(40))
    chunks = chunk_text(text, "resume", max_chars=120)

    assert len(chunks) > 3
    assert all(chunk.source == "resume" for chunk in chunks)
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_chunk_labels():
    assert Chunk("x", "resume").label == "Resume"
    assert Chunk("x", "job").label == "Job description"


def test_search_finds_the_matching_source():
    retriever = Retriever.from_texts(RESUME, JOB)

    sql_hits = retriever.search("How do you write SQL queries and joins?", k=3)
    assert sql_hits, "expected at least one SQL passage"
    assert any("SQL views" in hit.text or "SQL" in hit.text for hit in sql_hits)

    quality_hits = retriever.search("data quality validation rules duplicate records", k=3)
    assert quality_hits
    assert any("validation" in hit.text or "duplicate" in hit.text for hit in quality_hits)


def test_search_prefers_resume_for_personal_experience():
    retriever = Retriever.from_texts(RESUME, JOB)
    hits = retriever.search("dashboards Power BI reporting automation", k=4)

    assert hits
    assert any(hit.source == "resume" for hit in hits)


def test_search_without_matches_is_empty():
    retriever = Retriever.from_texts(RESUME, JOB)
    assert retriever.search("quantum chromodynamics lattice") == []
    assert retriever.search("") == []


def test_empty_retriever_is_safe():
    retriever = Retriever.from_texts("", "")
    assert retriever.is_empty() is True
    assert retriever.search("sql") == []
