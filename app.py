"""
InterviewCopilot entry point.

Running the file with no arguments opens the desktop window:

    py app.py

The same file also keeps small command-line commands that exercise the resume
and job description engines without the interface, which is handy when
something goes wrong:

    py app.py doctor
    py app.py list-resumes
    py app.py add-resume "Data Analyst Resume" "C:\\Users\\me\\resume.pdf"
    py app.py preview-resume 1
    py app.py add-job "Data Analyst" "C:\\Jobs\\jd.pdf" --company "Northwind"
    py app.py list-jobs
    py app.py gui

The packaged build is checked with:

    InterviewCopilot.exe --self-test --self-test-output report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import config
from modules.job_manager import JobManager
from modules.resume_manager import ResumeManager

REQUIRED_SELF_TEST_CHECKS = (
    "database",
    "managers",
    "retrieval",
    "ollama_client",
    "grounded_prompt",
    "question_detection",
    "gui_pages",
)


def run_self_test(output_path: str | None = None) -> int:
    """Check that a packaged build really works, without opening the window.

    Used by the Windows build pipeline: it proves the frozen executable can
    create its database, load its modules and build every page. It never talks
    to Ollama, so it does not need a model or an internet connection.
    """
    report: dict = {
        "app": config.APP_VERSION,
        "python": sys.version.split()[0],
        "frozen": bool(getattr(sys, "frozen", False)),
        "checks": {},
        "ok": False,
    }

    try:
        work = Path(tempfile.mkdtemp(prefix="interviewcopilot-selftest-"))
        config.ensure_directories()

        from database.db import get_setting, init_db

        db_path = work / "selftest.db"
        init_db(db_path)
        report["checks"]["database"] = (
            get_setting("ai.model", db_path=db_path) == config.DEFAULT_SETTINGS["ai.model"]
        )

        from modules.history_manager import HistoryManager
        from modules.job_manager import JobManager
        from modules.prep_manager import PrepManager
        from modules.resume_manager import ResumeManager

        resumes = ResumeManager(db_path=db_path, storage_dir=work / "resumes")
        jobs = JobManager(db_path=db_path, storage_dir=work / "jobs")
        prep = PrepManager(db_path=db_path)
        history = HistoryManager(db_path=db_path)
        report["checks"]["managers"] = len(prep.list_plans()) == 0 and not jobs.list_jobs()

        from modules.retrieval import Retriever

        retriever = Retriever.from_texts(
            "Built SQL views and Power BI dashboards.", "Strong SQL and Excel required."
        )
        report["checks"]["retrieval"] = bool(retriever.search("how do you use sql"))

        from modules.ollama_client import OllamaClient

        report["checks"]["ollama_client"] = OllamaClient().host.startswith("http://")

        class _OfflineClient:
            def chat(self, *_args, **_kwargs) -> str:
                return "offline self-test"

        from modules.answer_engine import AnswerEngine

        engine = AnswerEngine(_OfflineClient(), "SQL reporting", "SQL required")
        messages = engine.build_messages("How do you use SQL?")
        report["checks"]["grounded_prompt"] = "RESUME EXCERPTS" in messages[1]["content"]

        from modules.question_detector import QuestionDetector

        detector = QuestionDetector()
        report["checks"]["question_detection"] = bool(
            detector.feed("How do you measure data quality?")
        )

        for name in (
            "PySide6",
            "pypdf",
            "docx",
            "numpy",
            "sounddevice",
            "soundcard",
            "faster_whisper",
        ):
            report["checks"][f"installed:{name}"] = importlib.util.find_spec(name) is not None

        # Build the real window on Qt's offscreen platform.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from gui.main_window import MainWindow
        from gui.theme import apply_theme

        app = QApplication.instance() or QApplication([])
        apply_theme(app)
        window = MainWindow(
            resume_manager=resumes,
            job_manager=jobs,
            prep_manager=prep,
            history_manager=history,
        )
        report["checks"]["gui_pages"] = window.stack.count()
        window.close()
    except Exception as exc:  # noqa: BLE001 - the report carries the reason
        report["error"] = f"{type(exc).__name__}: {exc}"

    report["ok"] = all(bool(report["checks"].get(key)) for key in REQUIRED_SELF_TEST_CHECKS) and not report.get("error")

    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1


def cmd_gui(_: argparse.Namespace) -> int:
    try:
        from gui.main_window import run_app
    except ImportError as exc:
        print(
            "Error: the desktop interface needs PySide6.\n"
            f"  details: {exc}\n"
            "  install: py -m pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 2
    return run_app()


def cmd_doctor(_: argparse.Namespace) -> int:
    print(f"{config.APP_NAME} {config.APP_VERSION}")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Data folder : {config.DATA_DIR}")

    ok = True
    for module_name, label in (
        ("pypdf", "pypdf"),
        ("docx", "python-docx"),
        ("PySide6", "PySide6"),
    ):
        try:
            __import__(module_name)
            print(f"{label:<12}: installed")
        except ImportError:
            ok = False
            print(f"{label:<12}: MISSING - run: py -m pip install -r requirements.txt")

    print("Optional (audio / AI):")
    for module_name, label in (
        ("numpy", "numpy"),
        ("sounddevice", "microphone"),
        ("soundcard", "system audio"),
        ("faster_whisper", "speech model"),
    ):
        try:
            __import__(module_name)
            print(f"{label:<12}: installed")
        except ImportError:
            print(f"{label:<12}: not installed (that feature stays disabled)")

    config.ensure_directories()
    resumes = ResumeManager()
    jobs = JobManager()
    print(f"Database    : {config.DB_PATH} (ready)")
    print(f"Resumes     : {len(resumes.list_resumes())} profile(s)")
    print(f"Jobs        : {len(jobs.list_jobs())} profile(s)")
    return 0 if ok else 1


def cmd_add_resume(args: argparse.Namespace) -> int:
    profile = ResumeManager().add_resume(args.name, args.path)
    parsed = profile["parsed"]
    print(f"Added resume #{profile['id']} '{profile['name']}'")
    print(f"  Titles : {', '.join(parsed.get('job_titles') or ['(none detected)'])}")
    print(f"  Skills : {', '.join(parsed.get('skills') or ['(none detected)'])}")
    return 0


def cmd_list_resumes(_: argparse.Namespace) -> int:
    profiles = ResumeManager().list_resumes()
    if not profiles:
        print("No resume profiles yet.")
        return 0
    for profile in profiles:
        marker = "*" if profile["is_active"] else " "
        print(f"{marker} #{profile['id']:<3} {profile['name']}  ({profile['file_type']})")
    return 0


def cmd_preview_resume(args: argparse.Namespace) -> int:
    print(ResumeManager().preview(args.id, max_chars=args.chars))
    return 0


def cmd_add_job(args: argparse.Namespace) -> int:
    job = JobManager().add_job(
        args.title, args.path, company=args.company or "", resume_id=args.resume_id
    )
    analysis = job["analysis"]
    print(f"Added job #{job['id']} '{job['title']}'")
    print(f"  Skills         : {', '.join(analysis['technical_skills']) or '(none)'}")
    print(f"  Soft skills    : {', '.join(analysis['soft_skills']) or '(none)'}")
    print(f"  Questions ready: {len(job['questions'])}")
    return 0


def cmd_list_jobs(_: argparse.Namespace) -> int:
    jobs = JobManager().list_jobs()
    if not jobs:
        print("No job profiles yet.")
        return 0
    for job in jobs:
        company = f" @ {job['company']}" if job["company"] else ""
        resume = f"  [resume: {job['resume_name']}]" if job["resume_name"] else ""
        print(f"#{job['id']:<3} {job['title']}{company}{resume}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.py", description="InterviewCopilot (no arguments opens the desktop app)"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("gui", help="open the desktop window (default)").set_defaults(func=cmd_gui)
    sub.add_parser("doctor", help="check the environment").set_defaults(func=cmd_doctor)
    sub.add_parser("list-resumes", help="list resume profiles").set_defaults(func=cmd_list_resumes)
    sub.add_parser("list-jobs", help="list job profiles").set_defaults(func=cmd_list_jobs)

    add_resume = sub.add_parser("add-resume", help="import a PDF or DOCX resume")
    add_resume.add_argument("name")
    add_resume.add_argument("path")
    add_resume.set_defaults(func=cmd_add_resume)

    preview = sub.add_parser("preview-resume", help="print extracted resume text")
    preview.add_argument("id", type=int)
    preview.add_argument("--chars", type=int, default=2000)
    preview.set_defaults(func=cmd_preview_resume)

    add_job = sub.add_parser("add-job", help="import a job description file")
    add_job.add_argument("title")
    add_job.add_argument("path")
    add_job.add_argument("--company", default="")
    add_job.add_argument("--resume-id", type=int, default=None)
    add_job.set_defaults(func=cmd_add_job)

    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)

    # A windowed .exe has no console: stdout/stderr are None there.
    if sys.stdout is None:
        sys.stdout = io.StringIO()
    if sys.stderr is None:
        sys.stderr = io.StringIO()

    if "--self-test" in arguments:
        output = None
        if "--self-test-output" in arguments:
            index = arguments.index("--self-test-output")
            if index + 1 < len(arguments):
                output = arguments[index + 1]
        return run_self_test(output)

    if not arguments:
        arguments = ["gui"]  # double-clicking app.py opens the window

    parser = build_parser()
    args = parser.parse_args(arguments)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    try:
        return int(args.func(args))
    except Exception as exc:  # beginner-friendly error instead of a traceback
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
