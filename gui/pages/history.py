"""
Interview history page.

Log every interview: date, company, stage, outcome and free-text notes. Entries
can be linked to a stored job description and resume profile, so a later review
shows which version of your resume was in play.

Dates are calendar days (YYYY-MM-DD) - no time zone anywhere, because an
interview is "on Tuesday", not "at 14:03 UTC".
"""

from __future__ import annotations

from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gui.widgets import Card, confirm, divider, heading, muted, show_error
from modules.history_manager import OUTCOMES, STAGE_SUGGESTIONS


def _outcome_combo() -> QComboBox:
    combo = QComboBox()
    for value in OUTCOMES:
        combo.addItem(value.capitalize(), value)
    return combo


def _stage_combo() -> QComboBox:
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItem("")
    for stage in STAGE_SUGGESTIONS:
        combo.addItem(stage)
    combo.lineEdit().setPlaceholderText("e.g. Technical")
    return combo


def _date_edit(text: str = "") -> QDateEdit:
    edit = QDateEdit()
    edit.setCalendarPopup(True)
    edit.setDisplayFormat("yyyy-MM-dd")
    if text:
        edit.setDate(QDate.fromString(text, "yyyy-MM-dd"))
    else:
        edit.setDate(QDate.currentDate())
    return edit


class InterviewDialog(QDialog):
    """Quick "log an interview" dialog."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Log an interview")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(8)

        layout.addWidget(heading("Log an interview", level=2))
        layout.addWidget(
            muted("You can add notes, links to the job and more detail afterwards.")
        )

        layout.addWidget(QLabel("Job title"))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("e.g. Master Data Analyst")
        layout.addWidget(self.title_edit)

        layout.addWidget(QLabel("Company (optional)"))
        self.company_edit = QLineEdit()
        layout.addWidget(self.company_edit)

        date_row = QHBoxLayout()
        date_row.addWidget(QLabel("Date"), 0)
        self.date_edit = _date_edit()
        date_row.addWidget(self.date_edit, 0)
        date_row.addSpacing(16)
        date_row.addWidget(QLabel("Stage"), 0)
        self.stage_combo = _stage_combo()
        date_row.addWidget(self.stage_combo, 1)
        layout.addLayout(date_row)

        layout.addWidget(QLabel("Outcome"))
        self.outcome_combo = _outcome_combo()
        layout.addWidget(self.outcome_combo)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Add entry")
        save.setProperty("variant", "primary")
        save.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)

        self.title_edit.setFocus()

    def _accept(self) -> None:
        if not self.title_edit.text().strip():
            show_error(self, "Please enter the job title.", "Missing title")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "title": self.title_edit.text().strip(),
            "company": self.company_edit.text().strip(),
            "interview_date": self.date_edit.date().toString("yyyy-MM-dd"),
            "stage": self.stage_combo.currentText().strip(),
            "outcome": self.outcome_combo.currentData(),
        }


class HistoryPage(QWidget):
    data_changed = Signal()

    def __init__(self, history_manager, job_manager, resume_manager, notify=None):
        super().__init__()
        self.history = history_manager
        self.jobs = job_manager
        self.resumes = resume_manager
        self._notify = notify or (lambda message: None)
        self._current_id: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(heading("Interview history"))
        titles.addWidget(muted("A record of what you attended, how it went and what to remember."))
        header.addLayout(titles, 1)
        self.add_button = QPushButton("+  Log interview")
        self.add_button.setProperty("variant", "primary")
        self.add_button.clicked.connect(self._add_entry)
        header.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(240)
        self.list_widget.setMaximumWidth(360)
        self.list_widget.currentItemChanged.connect(self._on_selection)
        splitter.addWidget(self.list_widget)
        splitter.addWidget(self._build_detail())
        splitter.setSizes([280, 760])
        root.addWidget(splitter, 1)

        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_detail(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        card = Card()
        self.detail_title = QLabel("-")
        self.detail_title.setObjectName("H1")
        self.detail_title.setWordWrap(True)
        card.add(self.detail_title)
        self.detail_meta = muted()
        card.add(self.detail_meta)
        card.add(divider())

        card.add(muted("Job title"))
        self.title_edit = QLineEdit()
        card.add(self.title_edit)

        card.add(muted("Company"))
        self.company_edit = QLineEdit()
        card.add(self.company_edit)

        date_row = QHBoxLayout()
        date_block = QVBoxLayout()
        date_block.addWidget(muted("Date"))
        self.date_edit = _date_edit()
        date_block.addWidget(self.date_edit)
        stage_block = QVBoxLayout()
        stage_block.addWidget(muted("Stage"))
        self.stage_combo = _stage_combo()
        stage_block.addWidget(self.stage_combo)
        outcome_block = QVBoxLayout()
        outcome_block.addWidget(muted("Outcome"))
        self.outcome_combo = _outcome_combo()
        outcome_block.addWidget(self.outcome_combo)
        date_row.addLayout(date_block)
        date_row.addLayout(stage_block)
        date_row.addLayout(outcome_block)
        card.add_layout(date_row)

        links_row = QHBoxLayout()
        job_block = QVBoxLayout()
        job_block.addWidget(muted("Linked job description"))
        self.job_combo = QComboBox()
        job_block.addWidget(self.job_combo)
        resume_block = QVBoxLayout()
        resume_block.addWidget(muted("Linked resume"))
        self.resume_combo = QComboBox()
        resume_block.addWidget(self.resume_combo)
        links_row.addLayout(job_block)
        links_row.addLayout(resume_block)
        card.add_layout(links_row)

        card.add(muted("Notes - questions asked, what went well, what to improve"))
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlaceholderText(
            "e.g. Panel focused on duplicate vendor records; I should bring the "
            "dedup example next time."
        )
        card.add(self.notes_edit, 1)

        actions = QHBoxLayout()
        self.save_button = QPushButton("Save changes")
        self.save_button.setProperty("variant", "primary")
        self.save_button.clicked.connect(self._save)
        self.delete_button = QPushButton("Delete entry")
        self.delete_button.setProperty("variant", "danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.save_button)
        actions.addStretch(1)
        actions.addWidget(self.delete_button)
        card.add_layout(actions)

        layout.addWidget(card, 1)
        self._set_enabled(False)
        return container

    def _set_enabled(self, enabled: bool) -> None:
        for widget in (
            self.title_edit,
            self.company_edit,
            self.date_edit,
            self.stage_combo,
            self.outcome_combo,
            self.job_combo,
            self.resume_combo,
            self.notes_edit,
            self.save_button,
            self.delete_button,
        ):
            widget.setEnabled(enabled)

    # -------------------------------------------------------------- refresh
    def refresh(self, select_id: int | None = None) -> None:
        keep = select_id if select_id is not None else self._current_id
        entries = self.history.list_interviews()

        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for entry in entries:
            when = entry.get("interview_date") or "No date"
            label = f"{when}  -  {entry['title']}"
            if entry.get("company"):
                label += f" ({entry['company']})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, entry["id"])
            item.setToolTip(f"Outcome: {entry.get('outcome', '')}")
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        if not entries:
            self._current_id = None
            self._show_empty_state()
            return

        target_row = 0
        if keep is not None:
            for row in range(self.list_widget.count()):
                if self.list_widget.item(row).data(Qt.ItemDataRole.UserRole) == keep:
                    target_row = row
                    break
        self.list_widget.setCurrentRow(target_row)

    def _show_empty_state(self) -> None:
        self.detail_title.setText("No interviews logged yet")
        self.detail_meta.setText(
            "Click 'Log interview' after each conversation. Keeping a short record "
            "makes the next interview easier to prepare for."
        )
        self.title_edit.clear()
        self.company_edit.clear()
        self.notes_edit.clear()
        self._set_enabled(False)

    def _on_selection(self, current: QListWidgetItem | None, _previous=None) -> None:
        if current is None:
            self._show_empty_state()
            return
        entry = self.history.get_interview(int(current.data(Qt.ItemDataRole.UserRole)))
        if entry is None:
            self.refresh()
            return

        self._current_id = entry["id"]
        self._set_enabled(True)

        self.detail_title.setText(entry["title"])
        company = entry.get("company") or "No company set"
        self.detail_meta.setText(
            f"{company}   |   stage: {entry.get('stage') or 'not set'}   |   "
            f"outcome: {entry.get('outcome')}"
        )

        self.title_edit.setText(entry["title"])
        self.company_edit.setText(entry.get("company") or "")
        self.date_edit.setDate(
            QDate.fromString(entry.get("interview_date") or "", "yyyy-MM-dd")
            if entry.get("interview_date")
            else QDate.currentDate()
        )

        self.stage_combo.setCurrentText(entry.get("stage") or "")
        outcome_index = self.outcome_combo.findData(entry.get("outcome"))
        self.outcome_combo.setCurrentIndex(max(outcome_index, 0))

        self._fill_link_combos(entry.get("job_id"), entry.get("resume_id"))
        self.notes_edit.setPlainText(entry.get("notes") or "")

    def _fill_link_combos(self, job_id: int | None, resume_id: int | None) -> None:
        self.job_combo.blockSignals(True)
        self.job_combo.clear()
        self.job_combo.addItem("No job linked", None)
        for job in self.jobs.list_jobs():
            label = job["title"] + (f" - {job['company']}" if job.get("company") else "")
            self.job_combo.addItem(label, job["id"])
        index = self.job_combo.findData(job_id)
        self.job_combo.setCurrentIndex(index if index >= 0 else 0)
        self.job_combo.blockSignals(False)

        self.resume_combo.blockSignals(True)
        self.resume_combo.clear()
        self.resume_combo.addItem("No resume linked", None)
        for profile in self.resumes.list_resumes():
            self.resume_combo.addItem(profile["name"], profile["id"])
        index = self.resume_combo.findData(resume_id)
        self.resume_combo.setCurrentIndex(index if index >= 0 else 0)
        self.resume_combo.blockSignals(False)

    # -------------------------------------------------------------- actions
    def _add_entry(self) -> None:
        dialog = InterviewDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        try:
            entry = self.history.add_interview(**values)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not add the interview")
            return
        self.refresh(select_id=entry["id"])
        self._notify(f"Logged interview with {entry['title']} ({entry['interview_date']}).")
        self.data_changed.emit()

    def _save(self) -> None:
        if self._current_id is None:
            return
        job_id = self.job_combo.currentData()
        resume_id = self.resume_combo.currentData()
        try:
            self.history.update_interview(
                self._current_id,
                title=self.title_edit.text(),
                company=self.company_edit.text(),
                interview_date=self.date_edit.date().toString("yyyy-MM-dd"),
                stage=self.stage_combo.currentText(),
                outcome=self.outcome_combo.currentData(),
                notes=self.notes_edit.toPlainText(),
                job_id=job_id,
                resume_id=resume_id,
                clear_job=job_id is None,
                clear_resume=resume_id is None,
            )
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not save the entry")
            return
        self.refresh(select_id=self._current_id)
        self._notify("Interview entry saved.")
        self.data_changed.emit()

    def _delete(self) -> None:
        if self._current_id is None:
            return
        entry = self.history.get_interview(self._current_id)
        if entry is None:
            return
        if not confirm(
            self,
            "Delete interview entry",
            f"Delete the entry for '{entry['title']}' on {entry.get('interview_date') or 'no date'}?\n\n"
            "This cannot be undone.",
        ):
            return
        try:
            self.history.delete_interview(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not delete the entry")
            return
        self._current_id = None
        self.refresh()
        self._notify("Interview entry deleted.")
        self.data_changed.emit()
