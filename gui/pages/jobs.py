"""
Job description page: import a JD (file or pasted text), see the analysis,
link it to a resume profile, and read the generated question bank.

Analysis is done by ``modules.job_manager`` (deterministic, offline). Importing
runs on a worker thread because PDF/DOCX extraction can take a moment.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gui.widgets import (
    Card,
    ChipRow,
    bullets,
    confirm,
    divider,
    format_date,
    heading,
    muted,
    scrollable,
    show_error,
)
from gui.workers import run_task

_JOB_FILTER = "Job description documents (*.pdf *.docx *.txt)"


class JobDialog(QDialog):
    """Ask for the job title, company, description source and optional resume."""

    def __init__(self, resumes: list[dict], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Add job description")
        self.setMinimumWidth(600)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)

        layout.addWidget(heading("Add job description", level=2))
        layout.addWidget(
            muted("Upload a PDF/DOCX/TXT or paste the text. Analysis happens locally "
                  "and instantly.")
        )

        layout.addWidget(QLabel("Job title"))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("e.g. Master Data Analyst")
        layout.addWidget(self.title_edit)

        layout.addWidget(QLabel("Company (optional)"))
        self.company_edit = QLineEdit()
        self.company_edit.setPlaceholderText("e.g. Northwind Supply")
        layout.addWidget(self.company_edit)

        layout.addWidget(QLabel("Job description"))
        mode_row = QHBoxLayout()
        self.file_radio = QRadioButton("From a file")
        self.text_radio = QRadioButton("Paste text")
        self.file_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.file_radio)
        group.addButton(self.text_radio)
        mode_row.addWidget(self.file_radio)
        mode_row.addWidget(self.text_radio)
        mode_row.addStretch(1)
        layout.addLayout(mode_row)

        file_row = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("Choose a .pdf, .docx or .txt file")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(browse)
        layout.addLayout(file_row)

        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("Paste the full job description here ...")
        self.text_edit.setMinimumHeight(160)
        self.text_edit.hide()
        layout.addWidget(self.text_edit)

        layout.addWidget(QLabel("Link to resume profile (optional)"))
        self.resume_combo = QComboBox()
        self.resume_combo.addItem("No resume linked", None)
        for profile in resumes:
            suffix = " (active)" if profile.get("is_active") else ""
            self.resume_combo.addItem(f"{profile['name']}{suffix}", profile["id"])
        layout.addWidget(self.resume_combo)

        self.file_radio.toggled.connect(self._update_mode)
        self._update_mode()

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Add and analyze")
        save.setProperty("variant", "primary")
        save.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)

    def _update_mode(self) -> None:
        from_file = self.file_radio.isChecked()
        self.file_edit.setEnabled(from_file)
        self.text_edit.setVisible(not from_file)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select job description", "", _JOB_FILTER
        )
        if path:
            self.file_edit.setText(path)

    def _accept(self) -> None:
        if not self.title_edit.text().strip():
            show_error(self, "Please enter the job title.", "Missing title")
            return
        if self.file_radio.isChecked() and not self.file_edit.text().strip():
            show_error(self, "Please choose a job description file.", "Missing file")
            return
        if self.text_radio.isChecked() and not self.text_edit.toPlainText().strip():
            show_error(self, "Please paste the job description text.", "Missing text")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "title": self.title_edit.text().strip(),
            "company": self.company_edit.text().strip(),
            "path": self.file_edit.text().strip() if self.file_radio.isChecked() else None,
            "text": self.text_edit.toPlainText().strip() if self.text_radio.isChecked() else None,
            "resume_id": self.resume_combo.currentData(),
        }


class JobsPage(QWidget):
    data_changed = Signal()

    def __init__(self, job_manager, resume_manager, notify=None):
        super().__init__()
        self.jobs = job_manager
        self.resumes = resume_manager
        self._notify = notify or (lambda message: None)
        self._current_id: int | None = None
        self._linked_resume_id: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(heading("Job descriptions"))
        titles.addWidget(muted("Analyzed offline: skills, responsibilities and a question bank."))
        header.addLayout(titles, 1)
        self.add_button = QPushButton("+  Add job")
        self.add_button.setProperty("variant", "primary")
        self.add_button.clicked.connect(self._add_job)
        header.addWidget(self.add_button, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(240)
        self.list_widget.setMaximumWidth(380)
        self.list_widget.currentItemChanged.connect(self._on_selection)
        splitter.addWidget(self.list_widget)
        splitter.addWidget(self._build_detail())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([280, 760])
        root.addWidget(splitter, 1)

        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_detail(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        self.summary_card = Card()
        self.detail_title = QLabel("-")
        self.detail_title.setObjectName("H1")
        self.detail_title.setWordWrap(True)
        self.summary_card.add(self.detail_title)
        self.detail_meta = muted()
        self.summary_card.add(self.detail_meta)
        self.summary_card.add(divider())

        link_row = QHBoxLayout()
        link_row.addWidget(muted("Resume used for this job"), 0)
        self.resume_combo = QComboBox()
        link_row.addWidget(self.resume_combo, 1)
        self.save_link_button = QPushButton("Save link")
        self.save_link_button.clicked.connect(self._save_link)
        link_row.addWidget(self.save_link_button)
        self.summary_card.add_layout(link_row)
        layout.addWidget(self.summary_card)

        self.tabs = QTabWidget()

        # Analysis tab -----------------------------------------------------
        analysis_widget = QWidget()
        analysis_layout = QVBoxLayout(analysis_widget)
        analysis_layout.setContentsMargins(18, 16, 18, 18)
        analysis_layout.setSpacing(10)

        analysis_layout.addWidget(muted("Technical skills"))
        self.tech_row = ChipRow([], "None detected")
        analysis_layout.addWidget(self.tech_row)

        analysis_layout.addWidget(muted("Soft skills"))
        self.soft_row = ChipRow([], "None detected")
        analysis_layout.addWidget(self.soft_row)

        analysis_layout.addWidget(muted("Responsibilities"))
        self.responsibilities_label = bullets([])
        analysis_layout.addWidget(self.responsibilities_label)

        analysis_layout.addWidget(muted("Qualifications"))
        self.qualifications_label = bullets([])
        analysis_layout.addWidget(self.qualifications_label)

        analysis_layout.addWidget(muted("Keywords"))
        self.keywords_row = ChipRow([], "None detected")
        analysis_layout.addWidget(self.keywords_row)
        analysis_layout.addStretch(1)

        self.tabs.addTab(scrollable(analysis_widget), "Analysis")

        # Questions tab ----------------------------------------------------
        self.questions_tree = QTreeWidget()
        self.questions_tree.setHeaderHidden(True)
        self.questions_tree.setIndentation(16)
        self.tabs.addTab(self.questions_tree, "Questions")

        # Description tab --------------------------------------------------
        self.description_view = QPlainTextEdit()
        self.description_view.setReadOnly(True)
        self.description_view.setPlaceholderText("No description text stored.")
        self.tabs.addTab(self.description_view, "Description")

        layout.addWidget(self.tabs, 1)

        actions = QHBoxLayout()
        self.reanalyze_button = QPushButton("Re-analyze")
        self.reanalyze_button.clicked.connect(self._reanalyze)
        self.delete_button = QPushButton("Delete job")
        self.delete_button.setProperty("variant", "danger")
        self.delete_button.clicked.connect(self._delete)
        actions.addWidget(self.reanalyze_button)
        actions.addStretch(1)
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)

        self._set_buttons_enabled(False)
        return container

    def _set_buttons_enabled(self, enabled: bool) -> None:
        for button in (self.reanalyze_button, self.delete_button, self.save_link_button):
            button.setEnabled(enabled)
        self.resume_combo.setEnabled(enabled)

    # -------------------------------------------------------------- refresh
    def refresh(self, select_id: int | None = None) -> None:
        keep = select_id if select_id is not None else self._current_id
        jobs = self.jobs.list_jobs()

        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for job in jobs:
            label = job["title"]
            if job.get("company"):
                label += f" - {job['company']}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, job["id"])
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        if not jobs:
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
        self.detail_title.setText("No job descriptions yet")
        self.detail_meta.setText(
            "Click 'Add job' and upload a job description (or paste the text). "
            "It is analyzed instantly, with no AI model required."
        )
        self.tech_row.set_items([])
        self.soft_row.set_items([])
        self.keywords_row.set_items([])
        self.responsibilities_label.setText("")
        self.qualifications_label.setText("")
        self.questions_tree.clear()
        self.description_view.clear()
        self.resume_combo.clear()
        self._set_buttons_enabled(False)

    def _on_selection(self, current: QListWidgetItem | None, _previous=None) -> None:
        if current is None:
            self._show_empty_state()
            return
        job_id = int(current.data(Qt.ItemDataRole.UserRole))
        job = self.jobs.get_job(job_id)
        if job is None:
            self.refresh()
            return

        self._current_id = job_id
        self._set_buttons_enabled(True)

        self.detail_title.setText(job["title"])
        company = job.get("company") or "Company not set"
        analysis = job.get("analysis") or {}
        self.detail_meta.setText(
            f"{company}  |  added {format_date(job.get('created_at'))}  |  "
            f"{analysis.get('word_count', 0)} words  |  {len(job.get('questions') or [])} questions"
        )

        self._fill_resume_combo(job.get("resume_id"))

        self.tech_row.set_items(analysis.get("technical_skills") or [])
        self.soft_row.set_items(analysis.get("soft_skills") or [])
        self.keywords_row.set_items((analysis.get("keywords") or [])[:18])
        self.responsibilities_label.setText(self._bullet_text(analysis.get("responsibilities")))
        self.qualifications_label.setText(self._bullet_text(analysis.get("qualifications")))

        self._fill_questions(job.get("questions") or [])
        self.description_view.setPlainText(job.get("text") or "")
        self.tabs.setTabText(1, f"Questions ({len(job.get('questions') or [])})")

    @staticmethod
    def _bullet_text(items) -> str:
        items = items or []
        if not items:
            return "None detected"
        return "\n".join(f"\u2022  {item}" for item in items)

    def _fill_resume_combo(self, linked_id: int | None) -> None:
        self.resume_combo.blockSignals(True)
        self.resume_combo.clear()
        self.resume_combo.addItem("No resume linked", None)
        for profile in self.resumes.list_resumes():
            suffix = " (active)" if profile.get("is_active") else ""
            self.resume_combo.addItem(f"{profile['name']}{suffix}", profile["id"])
        index = self.resume_combo.findData(linked_id)
        self.resume_combo.setCurrentIndex(index if index >= 0 else 0)
        self.resume_combo.blockSignals(False)

    def _fill_questions(self, questions: list[dict]) -> None:
        self.questions_tree.clear()
        groups: dict[str, list[str]] = {}
        for item in questions:
            groups.setdefault(item.get("category") or "General", []).append(
                item.get("question") or ""
            )
        for category, items in groups.items():
            parent = QTreeWidgetItem([f"{category}  ({len(items)})"])
            parent.setExpanded(True)
            for question in items:
                parent.addChild(QTreeWidgetItem([question]))
            self.questions_tree.addTopLevelItem(parent)

    # -------------------------------------------------------------- actions
    def _add_job(self) -> None:
        dialog = JobDialog(self.resumes.list_resumes(), self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()

        self.add_button.setEnabled(False)
        self._notify(f"Analyzing '{values['title']}' ...")
        run_task(
            self,
            lambda: self.jobs.add_job(
                values["title"],
                values["path"],
                company=values["company"],
                text=values["text"],
                resume_id=values["resume_id"],
            ),
            on_success=self._added,
            on_error=self._failed,
        )

    def _added(self, job: dict) -> None:
        self.add_button.setEnabled(True)
        self.refresh(select_id=job["id"])
        self._notify(
            f"Added job '{job['title']}' with {len(job.get('questions') or [])} questions."
        )
        self.data_changed.emit()

    def _failed(self, message: str) -> None:
        self.add_button.setEnabled(True)
        self._notify("Import failed.")
        show_error(self, message, "Could not add job description")

    def _save_link(self) -> None:
        if self._current_id is None:
            return
        resume_id = self.resume_combo.currentData()
        try:
            if resume_id is None:
                self.jobs.update_job(self._current_id, clear_resume=True)
            else:
                self.jobs.update_job(self._current_id, resume_id=int(resume_id))
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not update the link")
            return
        self.refresh(select_id=self._current_id)
        self._notify("Resume link saved.")
        self.data_changed.emit()

    def _reanalyze(self) -> None:
        if self._current_id is None:
            return
        try:
            job = self.jobs.reanalyze(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not re-analyze")
            return
        self.refresh(select_id=job["id"])
        self._notify("Analysis refreshed.")

    def _delete(self) -> None:
        if self._current_id is None:
            return
        job = self.jobs.get_job(self._current_id)
        if job is None:
            return
        if not confirm(
            self,
            "Delete job description",
            f"Delete '{job['title']}'?\n\nIts analysis, question bank and stored copy "
            "of the description will be removed. This cannot be undone.",
        ):
            return
        try:
            self.jobs.delete_job(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not delete job")
            return
        self._current_id = None
        self.refresh()
        self._notify("Job description deleted.")
        self.data_changed.emit()
