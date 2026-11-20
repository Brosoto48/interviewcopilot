"""GUI smoke tests.

Run headless with the Qt "offscreen" platform so no display is needed. These
tests only prove the window and its pages build, that navigation works, and
that real data from the managers reaches the screens.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.main_window import MainWindow  # noqa: E402
from modules.job_manager import JobManager  # noqa: E402
from modules.resume_manager import ResumeManager  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def window(qt_app, tmp_path):
    db_path = tmp_path / "gui.db"
    resumes = ResumeManager(db_path=db_path, storage_dir=tmp_path / "resumes")
    jobs = JobManager(db_path=db_path, storage_dir=tmp_path / "jobs")
    win = MainWindow(resume_manager=resumes, job_manager=jobs)
    yield win
    win.close()
    win.deleteLater()
    qt_app.processEvents()


def test_main_window_has_seven_pages(window):
    assert window.stack.count() == 7
    pages = [window.stack.widget(i) for i in range(7)]
    for page in (
        window.dashboard_page,
        window.resumes_page,
        window.jobs_page,
        window.live_page,
        window.prep_page,
        window.history_page,
        window.settings_page,
    ):
        assert page in pages


def test_navigation_switches_pages(window):
    for index in range(window.stack.count()):
        window._navigate(index)
        assert window.stack.currentIndex() == index
        assert window.nav_buttons[index].isChecked()


def test_empty_states_render(window):
    assert "No resume profiles yet" in window.resumes_page.detail_title.text()
    assert "No job descriptions yet" in window.jobs_page.detail_title.text()
    assert window.dashboard_page.resume_stat.value.text() == "0"


def test_resume_and_job_appear_in_ui(window, resume_docx, job_text):
    manager = window.resume_manager
    profile = manager.add_resume("GUI Test", resume_docx)
    window.resumes_page.refresh(select_id=profile["id"])
    window.dashboard_page.refresh()

    assert "GUI Test" in window.resumes_page.detail_title.text()
    assert window.resumes_page.list_widget.count() == 1
    assert window.dashboard_page.resume_stat.value.text() == "1"
    assert "Data Analyst" in window.resumes_page.titles_row._items

    job = window.job_manager.add_job("Data Analyst", text=job_text, company="Northwind")
    window.jobs_page.refresh(select_id=job["id"])
    window.dashboard_page.refresh()

    assert "Data Analyst" in window.jobs_page.detail_title.text()
    assert window.dashboard_page.job_stat.value.text() == "1"
    assert window.jobs_page.questions_tree.topLevelItemCount() >= 3
    assert "SQL" in window.jobs_page.tech_row._items


def test_preparation_page_shows_plan_and_saves_note(window, resume_docx, job_text):
    profile = window.resume_manager.add_resume("Prep Resume", resume_docx)
    job = window.job_manager.add_job("Data Analyst", text=job_text, company="Northwind")
    plan = window.prep_manager.create_plan("Northwind round 1", profile["id"], job["id"])

    window.prep_page.refresh(select_id=plan["id"])
    window.dashboard_page.refresh()

    assert "Northwind round 1" in window.prep_page.plan_title.text()
    assert "Prep Resume" in window.prep_page.plan_meta.text()
    assert window.prep_page.question_list.count() >= 20
    assert window.dashboard_page.prep_stat.value.text() == "1"

    window.prep_page._fields["situation"].setPlainText("Weekly reports were manual.")
    window.prep_page._save_note()
    assert window.prep_page.progress_label.text().startswith("1 of")
    assert window.prep_page.question_list.item(0).text().startswith("\u2713")


    window.prep_page.refresh(select_id=plan["id"])
    assert "1 noted" in window.prep_page.list_widget.item(0).text()


def test_history_page_shows_logged_interview(window):
    entry = window.history_manager.add_interview(
        "Data Analyst",
        company="Northwind",
        interview_date="2026-05-01",
        stage="Technical",
        outcome="completed",
    )
    window.history_page.refresh(select_id=entry["id"])
    window.dashboard_page.refresh()

    assert "Data Analyst" in window.history_page.detail_title.text()
    assert "completed" in window.history_page.detail_meta.text()
    assert window.dashboard_page.history_stat.value.text() == "1"
    assert window.history_page.list_widget.count() == 1


def test_live_page_streams_answer_from_injected_engine(qt_app, tmp_path):
    import time

    from gui.pages.live import LivePage

    class StubEngine:
        def suggest(self, question, on_token=None, stop_event=None):
            for piece in ("Structured ", "answer."):
                if on_token is not None:
                    on_token(piece)
            return "Structured answer."

        def sources(self, question):
            return []

    db_path = tmp_path / "live.db"
    resumes = ResumeManager(db_path=db_path, storage_dir=tmp_path / "live-resumes")
    jobs = JobManager(db_path=db_path, storage_dir=tmp_path / "live-jobs")
    page = LivePage(resumes, jobs, engine_factory=lambda: StubEngine())

    page._analyse("Tell me about yourself")

    deadline = time.time() + 8
    while time.time() < deadline and "Structured answer." not in page.answer_box.toPlainText():
        qt_app.processEvents()
        time.sleep(0.02)

    assert "Structured answer." in page.answer_box.toPlainText()
    assert "Tell me about yourself" in page.question_label.text()
    assert page.copy_button.isEnabled()
    page.shutdown()


def test_settings_page_reads_and_saves(window, tmp_path):
    from database.db import get_setting

    page = window.settings_page
    page._editors["ai.model"].setText("qwen2.5:7b")
    page._save()
    assert get_setting("ai.model", db_path=page.db_path) == "qwen2.5:7b"
