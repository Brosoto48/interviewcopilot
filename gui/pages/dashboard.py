"""
Dashboard: a one-screen summary of what is stored and what comes next.

Counts come straight from the managers, so the numbers are always real. The
"coming next" list makes the roadmap visible inside the app so it is obvious
which parts are not built yet.
"""

from __future__ import annotations

import config
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from gui.widgets import Card, divider, heading, muted


class _StatCard(Card):
    def __init__(self, title: str, caption: str):
        super().__init__()
        self.value = QLabel("0")
        self.value.setObjectName("StatValue")
        self.add(self.value)
        self.add(divider())
        self.add(muted(title))
        self.caption = muted(caption)
        self.add(self.caption)

    def set(self, value: str, caption: str) -> None:
        self.value.setText(value)
        self.caption.setText(caption)


class DashboardPage(QWidget):
    def __init__(
        self,
        resume_manager,
        job_manager,
        prep_manager,
        history_manager,
        notify=None,
    ):
        super().__init__()
        self.resume_manager = resume_manager
        self.job_manager = job_manager
        self.prep_manager = prep_manager
        self.history_manager = history_manager
        self._notify = notify

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        root.addWidget(heading("Interview dashboard"))
        root.addWidget(
            muted(
                "Everything runs on this computer. Your resume, job descriptions and "
                "the database never leave the machine."
            )
        )

        self.resume_stat = _StatCard("Resume profiles", "No resume imported yet")
        self.job_stat = _StatCard("Job descriptions", "No job description imported yet")
        self.active_stat = _StatCard("Active resume", "Used for answer suggestions")
        self.prep_stat = _StatCard("Preparation plans", "Resume + job + STAR notes")
        self.history_stat = _StatCard("Interviews logged", "Your interview history")

        grid = QGridLayout()
        grid.setSpacing(14)
        for column, card in enumerate(
            (
                self.resume_stat,
                self.job_stat,
                self.active_stat,
                self.prep_stat,
                self.history_stat,
            )
        ):
            grid.addWidget(card, column // 3, column % 3)
        root.addLayout(grid)

        lower_row = QHBoxLayout()
        lower_row.setSpacing(14)

        self.next_card = Card("Coming next")
        self.next_hint = muted(
            "These parts are planned but not built yet - nothing here is active."
        )
        self.next_card.add(self.next_hint)
        lower_row.addWidget(self.next_card, 2)

        info_card = Card("Local storage")
        self.data_path = QLabel(str(config.DATA_DIR))
        self.data_path.setWordWrap(True)
        self.data_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info_card.add(muted("Data folder"))
        info_card.add(self.data_path)
        info_card.add(divider())
        info_card.add(muted(f"Version {config.APP_VERSION}"))
        info_card.add(muted("AI model and speech settings can be changed in Settings."))
        info_card.add_stretch()
        lower_row.addWidget(info_card, 2)

        root.addLayout(lower_row, 1)

        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        resumes = self.resume_manager.list_resumes()
        jobs = self.job_manager.list_jobs()
        plans = self.prep_manager.list_plans()
        interviews = self.history_manager.list_interviews()
        active = self.resume_manager.get_active_resume()

        self.resume_stat.set(str(len(resumes)), self._resume_caption(resumes))
        self.job_stat.set(str(len(jobs)), self._job_caption(jobs))
        self.active_stat.set(active["name"] if active else "-", "Used for answer suggestions")
        self.prep_stat.set(str(len(plans)), self._plan_caption(plans))
        self.history_stat.set(str(len(interviews)), self._history_caption(interviews))

        self._render_next_steps()

    @staticmethod
    def _resume_caption(resumes: list[dict]) -> str:
        if not resumes:
            return "Add a PDF or DOCX in Resume profiles"
        return f"Latest: {resumes[-1]['name']}"

    @staticmethod
    def _job_caption(jobs: list[dict]) -> str:
        if not jobs:
            return "Add a description in Job descriptions"
        latest = jobs[0]
        company = f" @ {latest['company']}" if latest.get("company") else ""
        return f"Latest: {latest['title']}{company}"

    @staticmethod
    def _plan_caption(plans: list[dict]) -> str:
        if not plans:
            return "Create one in Interview preparation"
        return f"Latest: {plans[0]['name']}"

    @staticmethod
    def _history_caption(interviews: list[dict]) -> str:
        if not interviews:
            return "Log one in Interview history"
        latest = interviews[0]
        when = latest.get("interview_date") or "no date"
        return f"Latest: {latest['title']} ({when})"

    def _render_next_steps(self) -> None:
        layout = self.next_card.body()
        # Remove previously rendered rows (everything after the hint label).
        while layout.count() > 2:
            item = layout.takeAt(2)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        steps = [
            ("Windows installer and portable build", "Phase 9"),
            ("First-run audio check on your own PC", "manual test"),
        ]
        for text, phase in steps:
            row = QHBoxLayout()
            row.setSpacing(8)
            row.addWidget(muted(text), 1)
            tag = QLabel(phase)
            tag.setObjectName("Chip")
            row.addWidget(tag, 0, Qt.AlignmentFlag.AlignRight)
            holder = QWidget()
            holder.setLayout(row)
            layout.addWidget(holder)

        if self.resume_manager.list_resumes() and self.job_manager.list_jobs():
            layout.addWidget(
                muted(
                    "Next: open Settings, click 'Test connection', then start a live "
                    "session or type a question by hand."
                )
            )
