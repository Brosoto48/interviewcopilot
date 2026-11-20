"""
Job description profiles: upload PDF/DOCX/TXT (or paste text), analyze it,
link it to a resume profile, and generate interview questions from it.

Analysis is deterministic keyword/section analysis - no AI model needed, which
means it works offline and instantly, and the same input always gives the same
output. Phase 5 (local LLM) can enrich these results later.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config
from database.db import get_connection, init_db
from modules.document_extractor import (
    DocumentExtractionError,
    extract_text,
    normalize_text,
)

# Canonical skill -> patterns that indicate it in a job description.
_SKILL_PATTERNS: dict[str, tuple[str, ...]] = {
    "Excel": (r"\bexcel\b", r"\bpivot tables?\b", r"\bv[\s-]?lookup\b", r"\bxlookup\b", r"\bmacros?\b"),
    "SQL": (r"\bsql\b", r"\bt-sql\b", r"\bpl/?sql\b", r"\bqueries\b", r"\bjoins?\b"),
    "Python": (r"\bpython\b", r"\bpandas\b"),
    "R": (r"\br\s*(?:programming|language)\b",),
    "Power BI": (r"\bpower\s*bi\b", r"\bdax\b", r"\bpower query\b"),
    "Tableau": (r"\btableau\b",),
    "Looker": (r"\blooker\b",),
    "Qlik": (r"\bqlik(?:view|sense)?\b",),
    "Data Modeling": (r"\bdata model(?:ing|s)?\b", r"\bstar schema\b", r"\bsnowflake schema\b"),
    "ETL": (r"\betl\b", r"\belt\b", r"\bdata pipelines?\b", r"\bintegration\b"),
    "Data Analysis": (r"\bdata analy(?:sis|tics|ze|zing)\b", r"\banalytics\b"),
    "Data Quality": (r"\bdata quality\b", r"\bdata cleansing\b", r"\bdata clean\b", r"\bvalidation rules?\b", r"\bdata governance\b"),
    "Master Data Management": (r"\bmaster data\b", r"\bmdm\b", r"\bdata stewardship\b", r"\bgolden record\b"),
    "Reporting": (r"\breporting\b", r"\bdashboards?\b", r"\breports?\b", r"\bkpis?\b"),
    "SAP": (r"\bsap\b",),
    "Oracle": (r"\boracle\b",),
    "SQL Server": (r"\bsql server\b", r"\bssms\b", r"\bssis\b", r"\bssrs\b"),
    "Snowflake": (r"\bsnowflake\b",),
    "Databricks": (r"\bdatabricks\b",),
    "Azure": (r"\bazure\b",),
    "AWS": (r"\baws\b", r"\bamazon web services\b"),
    "Google Cloud": (r"\bgcp\b", r"\bgoogle cloud\b", r"\bbigquery\b"),
    "Statistics": (r"\bstatistic(?:s|al)\b", r"\bregression\b", r"\bhypothesis testing\b"),
    "Forecasting": (r"\bforecast(?:ing)?\b", r"\bdemand planning\b"),
    "Process Improvement": (r"\bprocess improvement\b", r"\blean\b", r"\bsix sigma\b"),
    "Project Management": (r"\bproject management\b", r"\bpmp\b", r"\bagile\b", r"\bscrum\b"),
    "Stakeholder Management": (r"\bstakeholders?\b",),
    "Jira": (r"\bjira\b",),
    "Salesforce": (r"\bsalesforce\b",),
    "ERP": (r"\berp\b",),
    "SharePoint": (r"\bsharepoint\b",),
    "Git": (r"\bgit\b", r"\bversion control\b"),
}

_SOFT_SKILL_PATTERNS: dict[str, tuple[str, ...]] = {
    "Communication": (r"\bcommunication\b", r"\bverbal\b", r"\bwritten\b"),
    "Collaboration": (r"\bcollaborat\w*\b", r"\bteam(?:work| player)?\b", r"\bcross-functional\b"),
    "Problem Solving": (r"\bproblem[\s-]solving\b", r"\btroubleshoot\w*\b", r"\bcritical thinking\b"),
    "Attention to Detail": (r"\battention to detail\b", r"\bdetail[\s-]oriented\b", r"\baccuracy\b"),
    "Ownership": (r"\bownership\b", r"\bself-motivated\b", r"\bself-starter\b"),
    "Adaptability": (r"\badaptab\w*\b", r"\bflexib\w*\b"),
    "Leadership": (r"\bleadership\b", r"\bmentor\w*\b", r"\blead\b"),
    "Time Management": (r"\btime management\b", r"\bprioriti[sz]\w*\b", r"\bdeadlines?\b"),
    "Customer Focus": (r"\bcustomer[\s-](?:focus|service|centric)\b",),
}

_RESPONSIBILITY_VERBS = (
    "build", "create", "maintain", "manage", "develop", "analyze", "analyse",
    "design", "support", "ensure", "perform", "provide", "review", "monitor",
    "collaborate", "partner", "lead", "drive", "deliver", "implement", "document",
    "validate", "reconcile", "improve", "own", "coordinate", "prepare", "report",
    "audit", "clean", "govern", "migrate", "troubleshoot", "identify", "resolve",
)

_QUALIFICATION_HINTS = re.compile(
    r"\b(require[ds]?|qualification|bachelor|master|degree|diploma|certif\w+|"
    r"years? of experience|experience in|proficien\w+|knowledge of|familiar\w*|"
    r"ability to|must have|preferred)\b",
    re.IGNORECASE,
)

_BULLET_PREFIX = re.compile(r"^\s*(?:[-*•●▪◦‣·–—»]|\d+[.)])\s*")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "will", "have", "has",
    "are", "you", "your", "our", "their", "they", "them", "his", "her", "its",
    "not", "but", "all", "any", "can", "may", "must", "should", "would", "could",
    "about", "into", "over", "under", "such", "than", "then", "there", "these",
    "those", "was", "were", "been", "being", "who", "whom", "which", "while",
    "work", "working", "role", "position", "job", "team", "teams", "including",
    "using", "use", "used", "ability", "strong", "excellent", "plus", "etc",
    "across", "within", "also", "well", "new", "other", "more", "most", "per",
    "years", "year", "experience", "experienced", "required", "requirements",
    "responsibilities", "preferred", "description", "company", "candidate",
    "opportunity", "benefits", "equal", "employer", "salary",
}

_TITLE_HINTS = re.compile(
    r"\b(analyst|specialist|manager|engineer|developer|consultant|coordinator|"
    r"architect|administrator|scientist|director|associate|assistant|lead|intern)\b",
    re.IGNORECASE,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobManager:
    """CRUD for job application profiles plus job description analysis."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        storage_dir: str | Path | None = None,
    ):
        if db_path is None or storage_dir is None:
            config.ensure_directories()

        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        self.storage_dir = Path(storage_dir) if storage_dir is not None else config.JOB_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path)

    # -- create ------------------------------------------------------------
    def add_job(
        self,
        title: str,
        source_path: str | Path | None = None,
        company: str = "",
        text: str | None = None,
        resume_id: int | None = None,
    ) -> dict[str, Any]:
        """Import a job description from a file, or from pasted text."""
        job_title = (title or "").strip()
        if not job_title:
            raise ValueError("Job title is required.")

        if source_path is None and not (text and text.strip()):
            raise ValueError("Provide a job description file or paste the description text.")

        stored_name = ""
        source_file_name = ""
        file_type = ""
        file_size = 0
        body = ""

        if source_path is not None:
            source = Path(source_path)
            if not source.is_file():
                raise FileNotFoundError(f"File not found: {source}")
            if source.suffix.lower() not in config.SUPPORTED_JOB_EXTENSIONS:
                allowed = ", ".join(sorted(config.SUPPORTED_JOB_EXTENSIONS))
                raise ValueError(f"Unsupported file type '{source.suffix}'. Allowed: {allowed}")
            if source.stat().st_size > config.MAX_UPLOAD_BYTES:
                raise ValueError("File is larger than the 20 MB limit.")

            body = extract_text(source)
            stored_name = f"{uuid.uuid4().hex}{source.suffix.lower()}"
            shutil.copy2(source, self.storage_dir / stored_name)
            source_file_name = source.name
            file_type = source.suffix.lower().lstrip(".")
            file_size = source.stat().st_size
        else:
            body = normalize_text(text or "")

        analysis = analyze_job(body)
        questions = generate_questions(analysis, job_title=job_title)
        now = _now()

        try:
            with get_connection(self.db_path) as conn:
                cursor = conn.execute(
                    "INSERT INTO jobs (title, company, resume_id, source_file_name, stored_name, "
                    "file_type, file_size, text, analysis_json, questions_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        job_title,
                        (company or "").strip(),
                        resume_id,
                        source_file_name,
                        stored_name,
                        file_type,
                        file_size,
                        body,
                        json.dumps(analysis),
                        json.dumps(questions),
                        now,
                        now,
                    ),
                )
                job_id = int(cursor.lastrowid)
        except Exception:
            if stored_name:
                (self.storage_dir / stored_name).unlink(missing_ok=True)
            raise

        return self.get_job(job_id)

    # -- read --------------------------------------------------------------
    def list_jobs(self) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT j.id, j.title, j.company, j.resume_id, j.source_file_name, "
                "j.created_at, j.updated_at, r.name AS resume_name "
                "FROM jobs j LEFT JOIN resumes r ON r.id = j.resume_id ORDER BY j.id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT j.*, r.name AS resume_name FROM jobs j "
                "LEFT JOIN resumes r ON r.id = j.resume_id WHERE j.id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        job = dict(row)
        job.pop("stored_name", None)
        job["analysis"] = json.loads(job.pop("analysis_json") or "{}")
        job["questions"] = json.loads(job.pop("questions_json") or "[]")
        return job

    # -- update ------------------------------------------------------------
    def update_job(
        self,
        job_id: int,
        title: str | None = None,
        company: str | None = None,
        resume_id: int | None = None,
        clear_resume: bool = False,
    ) -> dict[str, Any]:
        assignments: list[str] = []
        params: list[Any] = []

        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ValueError("Job title cannot be empty.")
            assignments.append("title = ?")
            params.append(cleaned)
        if company is not None:
            assignments.append("company = ?")
            params.append(company.strip())
        if clear_resume:
            assignments.append("resume_id = NULL")
        elif resume_id is not None:
            assignments.append("resume_id = ?")
            params.append(resume_id)

        if not assignments:
            return self.get_job(job_id)

        assignments.append("updated_at = ?")
        params.append(_now())
        params.append(job_id)

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE id = ?", tuple(params)
            )
        if cursor.rowcount == 0:
            raise ValueError(f"Job profile {job_id} does not exist.")
        return self.get_job(job_id)

    def reanalyze(self, job_id: int) -> dict[str, Any]:
        """Re-run analysis and question generation on the stored description."""
        job = self.get_job(job_id)
        if job is None:
            raise ValueError(f"Job profile {job_id} does not exist.")
        analysis = analyze_job(job["text"])
        questions = generate_questions(analysis, job_title=job["title"])
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE jobs SET analysis_json = ?, questions_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(analysis), json.dumps(questions), _now(), job_id),
            )
        return self.get_job(job_id)

    # -- delete ------------------------------------------------------------
    def delete_job(self, job_id: int) -> None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT stored_name FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise ValueError(f"Job profile {job_id} does not exist.")
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        if row["stored_name"]:
            (self.storage_dir / row["stored_name"]).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Analysis helpers (pure functions - easy to test)
# ---------------------------------------------------------------------------

def analyze_job(text: str) -> dict[str, Any]:
    """Extract responsibilities, qualifications, skills and keywords."""
    normalized = normalize_text(text)
    lines = [line for line in normalized.split("\n") if line.strip()]
    bullets = [_clean_bullet(line) for line in lines if _BULLET_PREFIX.match(line)]
    paragraphs = [_clean_bullet(line) for line in lines if not _BULLET_PREFIX.match(line)]

    responsibilities: list[str] = []
    qualifications: list[str] = []
    for line in bullets + paragraphs:
        lowered = line.lower()
        if len(line) < 15:
            continue
        if _QUALIFICATION_HINTS.search(lowered) and not _starts_with_verb(lowered):
            qualifications.append(line)
        elif _starts_with_verb(lowered) or _BULLET_PREFIX.match(line):
            responsibilities.append(line)

    if not qualifications:
        qualifications = [
            line for line in paragraphs
            if _QUALIFICATION_HINTS.search(line.lower()) and line not in responsibilities
        ]

    technical_skills = _match_skills(normalized, _SKILL_PATTERNS)
    soft_skills = _match_skills(normalized, _SOFT_SKILL_PATTERNS)

    return {
        "responsibilities": _dedupe(responsibilities)[:25],
        "qualifications": _dedupe(qualifications)[:25],
        "technical_skills": technical_skills,
        "soft_skills": soft_skills,
        "keywords": _extract_keywords(normalized, technical_skills, soft_skills),
        "word_count": len(normalized.split()),
    }


def generate_questions(
    analysis: dict[str, Any],
    job_title: str = "",
    resume_profile: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Generate a preparation question bank from the job analysis."""
    skills = {skill.lower(): skill for skill in analysis.get("technical_skills", [])}
    questions: list[dict[str, str]] = []

    def add(question: str, category: str) -> None:
        if question not in {item["question"] for item in questions}:
            questions.append({"question": question, "category": category})

    title_text = f"the {job_title} role" if job_title else "this role"
    add(f"Tell me about yourself and why you are interested in {title_text}.", "Introduction")
    add("Walk me through your resume and the experience most relevant to this position.", "Introduction")

    skill_questions = {
        "excel": [
            ("Which Excel functions and features do you use most, and how have they helped you in a real project?", "Excel"),
            ("Describe a complex spreadsheet or report you built. How did you structure it and check it for errors?", "Excel"),
            ("How would you clean and summarize a messy dataset in Excel?", "Excel"),
        ],
        "sql": [
            ("How do you approach writing a SQL query for a business question you have never seen before?", "SQL"),
            ("Explain the difference between INNER JOIN and LEFT JOIN, and when you would use each.", "SQL"),
            ("Tell me about a time a SQL query you wrote returned unexpected results. How did you debug it?", "SQL"),
        ],
        "data analysis": [
            ("Walk me through how you take a vague business question and turn it into an analysis.", "Data Analysis"),
            ("How do you validate that an analysis is correct before presenting it?", "Data Analysis"),
            ("Describe an insight you found in data that changed a business decision.", "Data Analysis"),
        ],
        "master data management": [
            ("What does good master data management look like in practice?", "Master Data Management"),
            ("How have you handled duplicate or conflicting master records?", "Master Data Management"),
            ("Who should own master data, and how do you keep it accurate over time?", "Master Data Management"),
        ],
        "data quality": [
            ("How do you measure data quality, and which metrics do you track?", "Data Quality"),
            ("Describe a data quality issue you found and how you fixed the root cause.", "Data Quality"),
            ("What validation rules would you put in place for a new data source?", "Data Quality"),
        ],
        "reporting": [
            ("How do you decide what belongs on a dashboard versus in a detailed report?", "Reporting"),
            ("Tell me about a report or dashboard you designed from scratch.", "Reporting"),
        ],
        "power bi": [
            ("How do you structure a Power BI model, and how do you handle relationships?", "Power BI"),
        ],
        "tableau": [
            ("What is your approach to building a Tableau dashboard that non-technical users can follow?", "Tableau"),
        ],
        "python": [
            ("How have you used Python to automate analysis or reporting work?", "Technical"),
        ],
        "etl": [
            ("Describe a data pipeline you built or maintained. How did you handle failures?", "Technical"),
        ],
        "statistics": [
            ("How do you decide whether a difference in the data is meaningful or just noise?", "Data Analysis"),
        ],
        "forecasting": [
            ("Walk me through how you would build a forecast with limited historical data.", "Data Analysis"),
        ],
        "process improvement": [
            ("Tell me about a process you improved. What was the before and after?", "Behavioral"),
        ],
        "stakeholder management": [
            ("How do you handle a stakeholder who disagrees with your analysis?", "Behavioral"),
        ],
        "project management": [
            ("How do you keep a project on track when priorities change mid-way?", "Situational"),
        ],
        "sap": [
            ("Which SAP modules or transactions have you worked with, and for what purpose?", "Technical"),
        ],
        "sql server": [
            ("What SQL Server tools have you used, and how did you tune slow queries?", "SQL"),
        ],
        "snowflake": [
            ("How have you used Snowflake in your work?", "Technical"),
        ],
        "azure": [
            ("Which Azure data services have you used, and what did you build with them?", "Technical"),
        ],
        "aws": [
            ("Which AWS data services have you used, and what did you build with them?", "Technical"),
        ],
        "data modeling": [
            ("How do you design a data model for a new reporting requirement?", "Technical"),
        ],
    }

    for key, bank in skill_questions.items():
        if key in skills:
            for question, category in bank:
                add(question, category)

    for skill in analysis.get("technical_skills", []):
        if skill.lower() not in skill_questions:
            add(f"How have you used {skill} in your previous work?", "Technical")

    add("Tell me about a time you had to meet a tight deadline. How did you manage it?", "Behavioral")
    add("Describe a situation where you made a mistake at work. What did you do next?", "Behavioral")
    add("Tell me about a time you disagreed with a colleague or manager. How did you handle it?", "Behavioral")
    add("Describe a time you had to learn something new quickly to finish a task.", "Behavioral")
    add("How would you prioritize several urgent requests from different stakeholders?", "Situational")
    add("What would you do if you were given data that looked incorrect right before a meeting?", "Situational")
    add("What are your greatest strengths, and which one matters most for this role?", "Strengths and Weaknesses")
    add("What is an area you are working to improve, and what have you done about it?", "Strengths and Weaknesses")
    add("Where do you see yourself in three to five years?", "Career Goals")
    add("Why are you leaving your current role, and what are you looking for next?", "HR")
    add("What are your salary expectations for this position?", "Salary Expectations")

    return questions


def _match_skills(text: str, patterns: dict[str, tuple[str, ...]]) -> list[str]:
    found: list[str] = []
    for name, regexes in patterns.items():
        if any(re.search(pattern, text, re.IGNORECASE) for pattern in regexes):
            found.append(name)
    return found


def _extract_keywords(
    text: str,
    technical: list[str],
    soft: list[str],
    limit: int = 30,
) -> list[str]:
    counts: dict[str, int] = {}
    for word in re.findall(r"[A-Za-z][A-Za-z+#.\-]{2,}", text):
        lowered = word.lower().strip(".-")
        if lowered in _STOPWORDS or len(lowered) < 4:
            continue
        counts[lowered] = counts.get(lowered, 0) + 1

    ranked = sorted(
        (word for word, count in counts.items() if count >= 2),
        key=lambda word: (-counts[word], word),
    )

    keywords: list[str] = []
    for item in technical + soft + ranked:
        if item.lower() not in {k.lower() for k in keywords}:
            keywords.append(item)
        if len(keywords) >= limit:
            break
    return keywords


def _starts_with_verb(line: str) -> bool:
    first_word = re.split(r"\s+", line.strip())[0].lower().strip(",:;.")
    return first_word in _RESPONSIBILITY_VERBS


def _clean_bullet(line: str) -> str:
    return _BULLET_PREFIX.sub("", line).strip()


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result
