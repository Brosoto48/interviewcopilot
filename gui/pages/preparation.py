"""
Interview preparation page.

A plan pairs one resume with one job description. For each question in the
linked question bank you can write a STAR note:

    Situation  - what the situation was
    Task       - what you were responsible for
    Action     - what you actually did
    Result     - what changed (numbers if you have them)

The notes are stored per plan, so every application keeps its own answers.
Nothing is generated for you here - this screen only organises what you know.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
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

from gui.widgets import Card, confirm, divider, format_date, heading, muted, show_error
from modules.prep_manager import STAR_FIELDS

_FIELD_LABELS = {
    "situation": "Situation - what was going on?",
    "task": "Task - what were you responsible for?",
    "action": "Action - what did you actually do?",
    "result": "Result - what changed? Numbers if possible.",
}


class PlanDialog(QDialog):
    """Create a plan, or edit the name and pairing of an existing one."""

    def __init__(self, resumes, jobs, plan=None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Edit preparation plan" if plan else "New preparation plan")
        self.setMinimumWidth(540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)

        layout.addWidget(heading("Preparation plan", level=2))
        layout.addWidget(
            muted("Pair the resume version you are sending with the job you are "
                  "preparing for. Both can be changed later.")
        )

        layout.addWidget(QLabel("Plan name"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Northwind - first interview")
        layout.addWidget(self.name_edit)

        layout.addWidget(QLabel("Resume"))
        self.resume_combo = QComboBox()
        self.resume_combo.addItem("No resume linked", None)
        for profile in resumes:
            self.resume_combo.addItem(profile["name"], profile["id"])
        layout.addWidget(self.resume_combo)

        layout.addWidget(QLabel("Job description"))
        self.job_combo = QComboBox()
        self.job_combo.addItem("No job description linked", None)
        for job in jobs:
            label = job["title"] + (f" - {job['company']}" if job.get("company") else "")
            self.job_combo.addItem(label, job["id"])
        layout.addWidget(self.job_combo)

        if plan is not None:
            self.name_edit.setText(plan.get("name") or "")
            resume_index = self.resume_combo.findData(plan.get("resume_id"))
            self.resume_combo.setCurrentIndex(max(resume_index, 0))
            job_index = self.job_combo.findData(plan.get("job_id"))
            self.job_combo.setCurrentIndex(max(job_index, 0))

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Save plan" if plan else "Create plan")
        save.setProperty("variant", "primary")
        save.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)

        self.name_edit.setFocus()

    def _accept(self) -> None:
        if not self.name_edit.text().strip():
            show_error(self, "Please give the plan a name.", "Missing name")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "name": self.name_edit.text().strip(),
            "resume_id": self.resume_combo.currentData(),
            "job_id": self.job_combo.currentData(),
        }


class PreparationPage(QWidget):
    data_changed = Signal()

    def __init__(self, prep_manager, resume_manager, job_manager, notify=None):
        super().__init__()
        self.prep = prep_manager
        self.resumes = resume_manager
        self.jobs = job_manager
        self._notify = notify or (lambda message: None)

        self._current_id: int | None = None
        self._questions: list[dict] = []
        self._current_question: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(heading("Interview preparation"))
        titles.addWidget(muted("One plan per application: resume + job + your STAR notes."))
        header.addLayout(titles, 1)
        self.add_button = QPushButton("+  New plan")
        self.add_button.setProperty("variant", "primary")
        self.add_button.clicked.connect(self._add_plan)
        header.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(230)
        self.list_widget.setMaximumWidth(340)
        self.list_widget.currentItemChanged.connect(self._on_plan_selected)
        splitter.addWidget(self.list_widget)
        splitter.addWidget(self._build_detail())
        splitter.setSizes([260, 780])
        root.addWidget(splitter, 1)

        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_detail(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        self.summary_card = Card()
        self.plan_title = QLabel("-")
        self.plan_title.setObjectName("H1")
        self.plan_title.setWordWrap(True)
        self.summary_card.add(self.plan_title)
        self.plan_meta = muted()
        self.summary_card.add(self.plan_meta)
        self.summary_card.add(divider())

        plan_actions = QHBoxLayout()
        self.edit_button = QPushButton("Edit plan")
        self.edit_button.clicked.connect(self._edit_plan)
        self.delete_button = QPushButton("Delete plan")
        self.delete_button.setProperty("variant", "danger")
        self.delete_button.clicked.connect(self._delete_plan)
        plan_actions.addWidget(self.edit_button)
        plan_actions.addStretch(1)
        plan_actions.addWidget(self.delete_button)
        self.summary_card.add_layout(plan_actions)
        layout.addWidget(self.summary_card)

        notes_card = Card("Questions and STAR notes")
        header_row = QHBoxLayout()
        header_row.addWidget(
            muted("Pick a question, write the note, then click Save note."), 1
        )
        self.progress_label = QLabel("0 of 0 answered")
        self.progress_label.setObjectName("Chip")
        header_row.addWidget(self.progress_label, 0, Qt.AlignmentFlag.AlignRight)
        notes_card.add_layout(header_row)

        inner = QSplitter(Qt.Orientation.Horizontal)
        inner.setChildrenCollapsible(False)

        self.question_list = QListWidget()
        self.question_list.setMinimumWidth(240)
        self.question_list.currentItemChanged.connect(self._on_question_selected)
        inner.addWidget(self.question_list)
        inner.addWidget(self._build_star_editor())
        inner.setSizes([300, 460])
        notes_card.add(inner, 1)
        layout.addWidget(notes_card, 1)

        self._set_enabled(False)
        return container

    def _build_star_editor(self) -> QWidget:
        editor = QWidget()
        layout = QVBoxLayout(editor)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.question_label = QLabel("Select a question")
        self.question_label.setObjectName("H2")
        self.question_label.setWordWrap(True)
        layout.addWidget(self.question_label)

        self._fields: dict[str, QPlainTextEdit] = {}
        for field in STAR_FIELDS:
            layout.addWidget(muted(_FIELD_LABELS[field]))
            box = QPlainTextEdit()
            box.setFixedHeight(58)
            box.setPlaceholderText("Only facts from your own experience")
            self._fields[field] = box
            layout.addWidget(box)

        actions = QHBoxLayout()
        self.save_button = QPushButton("Save note")
        self.save_button.setProperty("variant", "primary")
        self.save_button.clicked.connect(self._save_note)
        self.clear_button = QPushButton("Clear note")
        self.clear_button.clicked.connect(self._clear_note)
        actions.addWidget(self.save_button)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addStretch(1)
        return editor

    def _set_enabled(self, enabled: bool) -> None:
        for button in (self.edit_button, self.delete_button):
            button.setEnabled(enabled)
        for box in self._fields.values():
            box.setEnabled(enabled)
        self.save_button.setEnabled(enabled)
        self.clear_button.setEnabled(enabled)
        self.question_list.setEnabled(enabled)

    # -------------------------------------------------------------- refresh
    def refresh(self, select_id: int | None = None) -> None:
        keep = select_id if select_id is not None else self._current_id
        plans = self.prep.list_plans()

        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for plan in plans:
            label = plan["name"]
            if plan.get("note_count"):
                label += f"   ({plan['note_count']} noted)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, plan["id"])
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        if not plans:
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
        self.plan_title.setText("No preparation plans yet")
        self.plan_meta.setText(
            "Click 'New plan' to pair a resume with a job description and start "
            "writing STAR notes."
        )
        self._questions = []
        self._current_question = ""
        self.question_list.clear()
        self.question_label.setText("Select a question")
        for box in self._fields.values():
            box.clear()
        self.progress_label.setText("0 of 0 answered")
        self._set_enabled(False)

    def _on_plan_selected(self, current: QListWidgetItem | None, _previous=None) -> None:
        if current is None:
            self._show_empty_state()
            return
        self._show_plan(int(current.data(Qt.ItemDataRole.UserRole)))

    def _show_plan(self, plan_id: int) -> None:
        plan = self.prep.get_plan(plan_id)
        if plan is None:
            self.refresh()
            return

        self._current_id = plan_id
        self._set_enabled(True)

        self.plan_title.setText(plan["name"])
        parts = [
            f"Resume: {plan.get('resume_name') or 'not linked'}",
            f"Job: {plan.get('job_title') or 'not linked'}"
            + (f" @ {plan['job_company']}" if plan.get("job_company") else ""),
            f"created {format_date(plan.get('created_at'))}",
        ]
        self.plan_meta.setText("   |   ".join(parts))

        self._questions = self.prep.questions_for_plan(plan_id)
        self._fill_questions(plan)
        self._update_progress(plan)

    def _fill_questions(self, plan: dict) -> None:
        notes = plan.get("notes") or {}
        self.question_list.blockSignals(True)
        self.question_list.clear()
        for item in self._questions:
            question = item.get("question") or ""
            noted = any(
                str((notes.get(question) or {}).get(field, "")).strip()
                for field in STAR_FIELDS
            )
            row = QListWidgetItem(("\u2713  " if noted else "\u2022  ") + question)
            row.setData(Qt.ItemDataRole.UserRole, question)
            row.setToolTip(item.get("category") or "")
            self.question_list.addItem(row)
        self.question_list.blockSignals(False)

        if self.question_list.count():
            self.question_list.setCurrentRow(0)
        else:
            self._current_question = ""
            self.question_label.setText("No questions for this plan yet")

    def _update_progress(self, plan: dict | None = None) -> None:
        if self._current_id is None:
            self.progress_label.setText("0 of 0 answered")
            return
        answered, total = self.prep.progress(self._current_id)
        self.progress_label.setText(f"{answered} of {total} answered")

    def _on_question_selected(self, current: QListWidgetItem | None, _previous=None) -> None:
        if current is None or self._current_id is None:
            self._current_question = ""
            return
        question = str(current.data(Qt.ItemDataRole.UserRole))
        self._current_question = question
        self.question_label.setText(question)

        note = self.prep.star_note(self._current_id, question)
        for field in STAR_FIELDS:
            self._fields[field].setPlainText(note.get(field, ""))

    # -------------------------------------------------------------- actions
    def _add_plan(self) -> None:
        dialog = PlanDialog(self.resumes.list_resumes(), self.jobs.list_jobs(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        try:
            plan = self.prep.create_plan(
                values["name"], resume_id=values["resume_id"], job_id=values["job_id"]
            )
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not create the plan")
            return
        self.refresh(select_id=plan["id"])
        self._notify(f"Preparation plan '{plan['name']}' created.")
        self.data_changed.emit()

    def _edit_plan(self) -> None:
        if self._current_id is None:
            return
        plan = self.prep.get_plan(self._current_id)
        if plan is None:
            return
        dialog = PlanDialog(
            self.resumes.list_resumes(), self.jobs.list_jobs(), plan=plan, parent=self
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        try:
            self.prep.update_plan(
                self._current_id,
                name=values["name"],
                resume_id=values["resume_id"],
                job_id=values["job_id"],
                clear_resume=values["resume_id"] is None,
                clear_job=values["job_id"] is None,
            )
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not update the plan")
            return
        self.refresh(select_id=self._current_id)
        self._notify("Preparation plan updated.")
        self.data_changed.emit()

    def _delete_plan(self) -> None:
        if self._current_id is None:
            return
        plan = self.prep.get_plan(self._current_id)
        if plan is None:
            return
        if not confirm(
            self,
            "Delete preparation plan",
            f"Delete '{plan['name']}' and all of its STAR notes?\n\nThis cannot be undone.",
        ):
            return
        try:
            self.prep.delete_plan(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not delete the plan")
            return
        self._current_id = None
        self.refresh()
        self._notify("Preparation plan deleted.")
        self.data_changed.emit()

    def _save_note(self) -> None:
        if self._current_id is None or not self._current_question:
            return
        try:
            self.prep.save_star_note(
                self._current_id,
                self._current_question,
                situation=self._fields["situation"].toPlainText(),
                task=self._fields["task"].toPlainText(),
                action=self._fields["action"].toPlainText(),
                result=self._fields["result"].toPlainText(),
            )
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not save the note")
            return

        # Re-read the plan so the tick marks and counter stay accurate.
        plan = self.prep.get_plan(self._current_id)
        if plan is not None:
            self._fill_questions(plan)
            self._update_progress(plan)
            self._reselect(self._current_question)
        self._notify("STAR note saved.")
        self.data_changed.emit()

    def _clear_note(self) -> None:
        if self._current_id is None or not self._current_question:
            return
        try:
            self.prep.clear_star_note(self._current_id, self._current_question)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not clear the note")
            return
        for box in self._fields.values():
            box.clear()
        plan = self.prep.get_plan(self._current_id)
        if plan is not None:
            self._fill_questions(plan)
            self._update_progress(plan)
            self._reselect(self._current_question)
        self._notify("Note cleared.")

    def _reselect(self, question: str) -> None:
        for row in range(self.question_list.count()):
            item = self.question_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == question:
                self.question_list.setCurrentRow(row)
                return
