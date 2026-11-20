"""
Settings page (shell).

Phase 2 only needs the handful of values used by later phases (AI model, speech
model, audio capture). The page reads and writes the ``settings`` table, so the
values are stored in the same database as everything else.

Editable fields are described by SETTINGS_FIELDS; add a row there and the form
grows automatically. Values are plain text - the modules that use them validate
them when they run.
"""

from __future__ import annotations

import config
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from database.db import get_setting, init_db, set_setting
from gui.widgets import Card, divider, heading, muted, show_error, show_info
from gui.workers import run_task
from modules.ollama_client import OllamaClient

# key, label, hint, kind
SETTINGS_FIELDS = [
    ("ai.model", "Ollama model", "Default: qwen2.5:3b (fits low-VRAM machines)", "text"),
    ("ai.ollama_host", "Ollama address", "Default: http://127.0.0.1:11434", "text"),
    ("ai.temperature", "Answer temperature", "0.0 = very literal, 1.0 = more creative. Default 0.4", "text"),
    ("ai.num_ctx", "Context size", "Tokens of context per request. Default 4096", "text"),
    ("stt.model", "Speech model", "faster-whisper model, e.g. base.en or small.en", "text"),
    ("stt.device", "Speech device", "cpu (safe default) or cuda", "text"),
    ("audio.use_system_audio", "Capture system audio", "Record the interviewer's voice from the PC output", "bool"),
    ("audio.input_device", "Microphone device", "Leave empty to use the Windows default microphone", "text"),
]


class SettingsPage(QWidget):
    def __init__(self, db_path=None, notify=None):
        super().__init__()
        self.db_path = db_path if db_path is not None else config.DB_PATH
        self._notify = notify or (lambda message: None)
        init_db(self.db_path)

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        root.addWidget(heading("Settings"))
        root.addWidget(
            muted("These values are stored locally and used by the AI, speech and audio "
                  "modules in later phases.")
        )

        form_card = Card("Models and audio")
        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        form.setSpacing(12)
        form.setLabelAlignment(form.labelAlignment())

        self._editors: dict[str, QWidget] = {}
        for key, label, hint, kind in SETTINGS_FIELDS:
            editor: QWidget
            if kind == "bool":
                editor = QCheckBox(hint)
            else:
                editor = QLineEdit()
                editor.setPlaceholderText(hint)
            self._editors[key] = editor
            form.addRow(QLabel(label), editor)

        form_card.add_layout(form)
        form_card.add(divider())

        ollama_row = QHBoxLayout()
        self.test_button = QPushButton("Test connection")
        self.test_button.clicked.connect(self._test_connection)
        self.download_button = QPushButton("Download model")
        self.download_button.clicked.connect(self._download_model)
        ollama_row.addWidget(self.test_button)
        ollama_row.addWidget(self.download_button)
        ollama_row.addStretch(1)
        form_card.add_layout(ollama_row)

        actions = QHBoxLayout()
        actions.addStretch(1)
        self.reset_button = QPushButton("Restore defaults")
        self.reset_button.clicked.connect(self._restore_defaults)
        self.save_button = QPushButton("Save settings")
        self.save_button.setProperty("variant", "primary")
        self.save_button.clicked.connect(self._save)
        actions.addWidget(self.reset_button)
        actions.addWidget(self.save_button)
        form_card.add_layout(actions)
        root.addWidget(form_card)

        storage_card = Card("Local storage")
        storage_card.add(muted("Data folder"))
        data_label = QLabel(str(config.DATA_DIR))
        data_label.setWordWrap(True)
        storage_card.add(data_label)
        storage_card.add(muted("Database"))
        db_label = QLabel(str(self.db_path))
        db_label.setWordWrap(True)
        storage_card.add(db_label)
        storage_card.add(divider())
        open_button = QPushButton("Open data folder")
        open_button.clicked.connect(self._open_data_folder)
        storage_card.add(open_button, 0)
        root.addWidget(storage_card)

        root.addStretch(1)
        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        for key, _label, _hint, kind in SETTINGS_FIELDS:
            value = get_setting(key, default=config.DEFAULT_SETTINGS.get(key, ""), db_path=self.db_path)
            editor = self._editors[key]
            if isinstance(editor, QCheckBox):
                editor.setChecked(str(value).lower() in ("1", "true", "yes", "on"))
            elif isinstance(editor, QLineEdit):
                editor.setText("" if value is None else str(value))

    def _save(self) -> None:
        try:
            for key, _label, _hint, kind in SETTINGS_FIELDS:
                editor = self._editors[key]
                if isinstance(editor, QCheckBox):
                    value = "true" if editor.isChecked() else "false"
                else:
                    value = editor.text().strip()
                set_setting(key, value, db_path=self.db_path)
        except Exception as exc:  # noqa: BLE001
            show_error(self, str(exc), "Could not save settings")
            return
        self._notify("Settings saved.")

    def _client(self) -> OllamaClient:
        return OllamaClient(
            host=self._editors["ai.ollama_host"].text().strip(),
            model=self._editors["ai.model"].text().strip(),
        )

    def _test_connection(self) -> None:
        self.test_button.setEnabled(False)
        self._notify("Checking Ollama ...")
        run_task(
            self,
            lambda: self._client().list_models(),
            on_success=self._connection_ok,
            on_error=self._connection_failed,
        )

    def _connection_ok(self, models: list[str]) -> None:
        self.test_button.setEnabled(True)
        model = self._editors["ai.model"].text().strip()
        installed = any(
            name == model or name.startswith(model + ":") for name in models
        )
        listing = "\n".join(f"- {name}" for name in models) or "(no models downloaded yet)"
        if installed:
            show_info(self, f"Ollama is running and '{model}' is installed.\n\nModels:\n{listing}")
            self._notify("Ollama connection OK.")
        else:
            show_info(
                self,
                f"Ollama is running, but '{model}' is not installed yet.\n\n"
                f"Click 'Download model' to get it.\n\nModels:\n{listing}",
                "Model not downloaded",
            )

    def _connection_failed(self, message: str) -> None:
        self.test_button.setEnabled(True)
        show_error(self, message, "Ollama not reachable")

    def _download_model(self) -> None:
        model = self._editors["ai.model"].text().strip() or "qwen2.5:3b"
        self.download_button.setEnabled(False)
        self._notify(f"Downloading '{model}'. This can take several minutes.")
        run_task(
            self,
            lambda: self._client().pull_model(model),
            on_success=self._download_done,
            on_error=self._download_failed,
        )

    def _download_done(self, model: str) -> None:
        self.download_button.setEnabled(True)
        show_info(self, f"'{model}' is ready. You can close this and open Live interview.")
        self._notify(f"Model '{model}' downloaded.")

    def _download_failed(self, message: str) -> None:
        self.download_button.setEnabled(True)
        show_error(self, message, "Model download failed")

    def _restore_defaults(self) -> None:
        for key, _label, _hint, kind in SETTINGS_FIELDS:
            default = config.DEFAULT_SETTINGS.get(key, "")
            editor = self._editors[key]
            if isinstance(editor, QCheckBox):
                editor.setChecked(str(default).lower() == "true")
            elif isinstance(editor, QLineEdit):
                editor.setText(default)
        self._notify("Defaults loaded - click Save settings to store them.")

    def _open_data_folder(self) -> None:
        config.ensure_directories()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(config.DATA_DIR)))
