"""
Resume profiles page: import PDF/DOCX resumes, keep several profiles, choose
which one is active, rename, replace the document, and delete.

All work goes through ``modules.resume_manager.ResumeManager`` - the page only
formats the results. Import and replacement run on a worker thread because
extracting a document takes a moment.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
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

from gui.widgets import (
    Card,
    ChipRow,
    bullets,
    confirm,
    divider,
    format_date,
    format_size,
    heading,
    muted,
    show_error,
    show_info,
)
from gui.workers import run_task

_FILE_FILTER = "Resume documents (*.pdf *.docx)"


class ResumeDialog(QDialog):
    """Ask for a profile name and the resume file to import."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Add resume profile")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        layout.addWidget(heading("Add resume profile", level=2))
        layout.addWidget(
            muted("PDF or DOCX. The file is copied into the app's data folder, so the "
                  "original can be moved or deleted afterwards.")
        )

        layout.addWidget(QLabel("Profile name"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Data Analyst - current")
        layout.addWidget(self.name_edit)

        layout.addWidget(QLabel("Resume file"))
        file_row = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("Choose a .pdf or .docx file")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(browse)
        layout.addLayout(file_row)

        layout.addSpacing(4)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        save = QPushButton("Add profile")
        save.setProperty("variant", "primary")
        save.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout.addLayout(buttons)

        self.name_edit.setFocus()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select resume", "", _FILE_FILTER)
        if path:
            self.file_edit.setText(path)

    def _accept(self) -> None:
        if not self.name_edit.text().strip():
            show_error(self, "Please give the profile a name.", "Missing name")
            return
        if not self.file_edit.text().strip():
            show_error(self, "Please choose a resume file.", "Missing file")
            return
        self.accept()

    def values(self) -> tuple[str, str]:
        return self.name_edit.text().strip(), self.file_edit.text().strip()


class ResumesPage(QWidget):
    data_changed = Signal()

    def __init__(self, resume_manager, notify=None):
        super().__init__()
        self.manager = resume_manager
        self._notify = notify or (lambda message: None)
        self._current_id: int | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(heading("Resume profiles"))
        titles.addWidget(muted("Import several versions and switch the one in use."))
        header.addLayout(titles, 1)
        self.add_button = QPushButton("+  Add resume")
        self.add_button.setProperty("variant", "primary")
        self.add_button.clicked.connect(self._add_resume)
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
        splitter.setStretchFactor(0, 0)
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

        self.detail_card = Card()
        self.detail_title = QLabel("-")
        self.detail_title.setObjectName("H1")
        self.detail_title.setWordWrap(True)
        self.detail_card.add(self.detail_title)

        self.detail_meta = muted()
        self.detail_card.add(self.detail_meta)
        self.detail_card.add(divider())

        self.detail_card.add(muted("Job titles detected in this resume"))
        self.titles_row = ChipRow([], "None detected - check the document layout")
        self.detail_card.add(self.titles_row)

        self.detail_card.add(muted("Skills detected in this resume"))
        self.skills_row = ChipRow([], "None detected")
        self.detail_card.add(self.skills_row)

        self.detail_card.add(muted("Experience"))
        self.experience_label = bullets([])
        self.detail_card.add(self.experience_label)

        self.detail_card.add(muted("Extracted text (first 4000 characters)"))
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMinimumHeight(180)
        self.preview.setPlaceholderText("Select a resume profile to see its text.")
        self.detail_card.add(self.preview, 1)

        layout.addWidget(self.detail_card, 1)

        actions = QHBoxLayout()
        self.active_button = QPushButton("Use this resume")
        self.active_button.clicked.connect(self._set_active)
        self.rename_button = QPushButton("Rename")
        self.rename_button.clicked.connect(self._rename)
        self.replace_button = QPushButton("Replace file...")
        self.replace_button.clicked.connect(self._replace_file)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setProperty("variant", "danger")
        self.delete_button.clicked.connect(self._delete)

        actions.addWidget(self.active_button)
        actions.addWidget(self.rename_button)
        actions.addWidget(self.replace_button)
        actions.addStretch(1)
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)

        self._set_buttons_enabled(False)
        return container

    def _set_buttons_enabled(self, enabled: bool) -> None:
        for button in (
            self.active_button,
            self.rename_button,
            self.replace_button,
            self.delete_button,
        ):
            button.setEnabled(enabled)

    # -------------------------------------------------------------- refresh
    def refresh(self, select_id: int | None = None) -> None:
        keep = select_id if select_id is not None else self._current_id
        profiles = self.manager.list_resumes()

        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for profile in profiles:
            label = f"{profile['name']}"
            if profile.get("is_active"):
                label += "   (active)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, profile["id"])
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

        if not profiles:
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
        self.detail_title.setText("No resume profiles yet")
        self.detail_meta.setText(
            "Click 'Add resume' to import your first PDF or DOCX. The first profile "
            "becomes the active one automatically."
        )
        self.titles_row.set_items([])
        self.skills_row.set_items([])
        self.experience_label.setText("")
        self.preview.clear()
        self._set_buttons_enabled(False)

    def _on_selection(self, current: QListWidgetItem | None, _previous=None) -> None:
        if current is None:
            self._show_empty_state()
            return
        resume_id = current.data(Qt.ItemDataRole.UserRole)
        profile = self.manager.get_resume(int(resume_id))
        if profile is None:
            self.refresh()
            return

        self._current_id = int(resume_id)
        self._set_buttons_enabled(True)

        self.detail_title.setText(profile["name"])
        size = format_size(profile.get("file_size"))
        self.detail_meta.setText(
            f"ID {profile['id']}  |  {profile.get('file_type', '').upper()}  |  {size}  |  "
            f"added {format_date(profile.get('created_at'))}"
        )

        parsed = profile.get("parsed") or {}
        self.titles_row.set_items(parsed.get("job_titles") or [])

        skills = list(parsed.get("skills") or [])
        for project in parsed.get("projects") or []:
            for skill in project.get("skills", []) if isinstance(project, dict) else []:
                if skill not in skills:
                    skills.append(skill)
        self.skills_row.set_items(skills)

        experience_lines = []
        for job in parsed.get("experience") or []:
            title = job.get("title") or "Role"
            company = job.get("company") or "Company not detected"
            dates = job.get("dates") or "dates not detected"
            experience_lines.append(f"{title} - {company} ({dates})")
        self.experience_label.setText(
            "\n".join(f"\u2022  {line}" for line in experience_lines) or "None detected"
        )
        if not experience_lines:
            self.experience_label.setObjectName("Muted")

        text = profile.get("text") or ""
        self.preview.setPlainText(text[:4000] + ("\n[...]" if len(text) > 4000 else ""))

        self.active_button.setEnabled(not profile.get("is_active"))
        self.active_button.setText(
            "Active resume" if profile.get("is_active") else "Use this resume"
        )

    # -------------------------------------------------------------- actions
    def _add_resume(self) -> None:
        dialog = ResumeDialog(self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        name, path = dialog.values()

        self.add_button.setEnabled(False)
        self._notify(f"Importing '{path}' ...")
        run_task(
            self,
            lambda: self.manager.add_resume(name, path),
            on_success=self._added,
            on_error=self._failed_import,
        )

    def _added(self, profile: dict) -> None:
        self.add_button.setEnabled(True)
        self.refresh(select_id=profile["id"])
        self._notify(f"Added resume '{profile['name']}'.")
        self.data_changed.emit()

    def _failed_import(self, message: str) -> None:
        self.add_button.setEnabled(True)
        self._notify("Import failed.")
        show_error(
            self,
            f"{message}\n\nOnly PDF and DOCX files are supported. Scanned (image-only) "
            "PDFs cannot be read.",
            "Could not import resume",
        )

    def _set_active(self) -> None:
        if self._current_id is None:
            return
        try:
            self.manager.set_active_resume(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc))
            return
        self.refresh()
        self._notify("Active resume updated.")
        self.data_changed.emit()

    def _rename(self) -> None:
        if self._current_id is None:
            return
        current = self.manager.get_resume(self._current_id)
        name, ok = QInputDialog.getText(
            self, "Rename profile", "New name:", QLineEdit.EchoMode.Normal,
            current["name"] if current else "",
        )
        if not ok:
            return
        try:
            self.manager.rename_resume(self._current_id, name)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not rename profile")
            return
        self.refresh()
        self.data_changed.emit()

    def _replace_file(self) -> None:
        if self._current_id is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Select replacement resume", "", _FILE_FILTER)
        if not path:
            return
        resume_id = self._current_id
        self.replace_button.setEnabled(False)
        self._notify("Replacing document and re-reading it ...")
        run_task(
            self,
            lambda: self.manager.replace_resume_file(resume_id, path),
            on_success=lambda profile: self._replaced(profile),
            on_error=self._failed_replace,
        )

    def _replaced(self, profile: dict | None) -> None:
        self.replace_button.setEnabled(True)
        self.refresh(select_id=profile["id"] if profile else self._current_id)
        self._notify("Resume document replaced.")
        show_info(self, "The new document was read and the profile was updated.")
        self.data_changed.emit()

    def _failed_replace(self, message: str) -> None:
        self.replace_button.setEnabled(True)
        show_error(self, message, "Could not replace the document")

    def _delete(self) -> None:
        if self._current_id is None:
            return
        profile = self.manager.get_resume(self._current_id)
        if profile is None:
            return
        if not confirm(
            self,
            "Delete resume profile",
            f"Delete '{profile['name']}'?\n\nThis removes the profile and its stored copy "
            "of the document. It cannot be undone.",
        ):
            return
        try:
            self.manager.delete_resume(self._current_id)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not delete profile")
            return
        self._current_id = None
        self.refresh()
        self._notify("Resume profile deleted.")
        self.data_changed.emit()
