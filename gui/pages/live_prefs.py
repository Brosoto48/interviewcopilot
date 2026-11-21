"""
The answer format and length selectors, with their remembered preferences.

Kept separate from the answer panel so both stay small. The selectors are part
of the live interface: changing them while an interview is running takes effect
on the *next* answer and never touches audio capture or transcription.
"""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QHBoxLayout

from database.db import get_setting, set_setting
from gui.widgets import muted
from modules.answer_formats import (
    ANSWER_FORMAT_ORDER,
    ANSWER_FORMATS,
    ANSWER_LENGTH_ORDER,
    ANSWER_LENGTHS,
    DEFAULT_ANSWER_FORMAT,
    DEFAULT_ANSWER_LENGTH,
)


def _read_setting(key: str, default: str) -> str:
    try:
        return str(get_setting(key) or default)
    except Exception:  # noqa: BLE001 - settings are optional for this widget
        return default


def _write_setting(key: str, value: str) -> str | None:
    try:
        set_setting(key, value)
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


class AnswerPreferenceMixin:
    """Builds the two selectors and remembers what the user picked."""

    def _build_selectors(self) -> QHBoxLayout:
        selectors = QHBoxLayout()
        selectors.addWidget(muted("Answers as"), 0)
        self.format_combo = QComboBox()
        self.format_combo.setMinimumWidth(240)
        for key in ANSWER_FORMAT_ORDER:
            self.format_combo.addItem(ANSWER_FORMATS[key]["label"], key)
        self.format_combo.setToolTip(
            "The shape of the answer. It is sent to the AI with every question, so "
            "changing it mid-interview affects the next answer without stopping audio."
        )
        self.format_combo.currentIndexChanged.connect(self._format_changed)
        selectors.addWidget(self.format_combo, 1)

        selectors.addWidget(muted("Length"), 0)
        self.length_combo = QComboBox()
        self.length_combo.setMinimumWidth(110)
        for key in ANSWER_LENGTH_ORDER:
            self.length_combo.addItem(ANSWER_LENGTHS[key]["label"], key)
        self.length_combo.setToolTip(
            "How long the answer may be. It works with every format."
        )
        self.length_combo.currentIndexChanged.connect(self._length_changed)
        selectors.addWidget(self.length_combo, 0)

        self._load_preferences()
        return selectors

    def _load_preferences(self) -> None:
        stored_format = _read_setting("answer.format", DEFAULT_ANSWER_FORMAT)
        if stored_format not in ANSWER_FORMATS:
            stored_format = DEFAULT_ANSWER_FORMAT
        stored_length = _read_setting("answer.length", DEFAULT_ANSWER_LENGTH)
        if stored_length not in ANSWER_LENGTHS:
            stored_length = DEFAULT_ANSWER_LENGTH

        for combo, value in (
            (self.format_combo, stored_format),
            (self.length_combo, stored_length),
        ):
            index = combo.findData(value)
            combo.blockSignals(True)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.blockSignals(False)

    def reload_preferences(self) -> None:
        """Re-read the saved choices (used when another page changed them)."""
        self._load_preferences()

    def _format_changed(self, *_args) -> None:
        key = str(self.format_combo.currentData() or DEFAULT_ANSWER_FORMAT)
        problem = _write_setting("answer.format", key)
        if problem:
            self.notify(f"Could not save the answer format: {problem}")
            return
        # Deliberately no interruption of audio or transcription.
        self.notify(f"Answers will be written as: {self.format_combo.currentText()}.")

    def _length_changed(self, *_args) -> None:
        key = str(self.length_combo.currentData() or DEFAULT_ANSWER_LENGTH)
        problem = _write_setting("answer.length", key)
        if problem:
            self.notify(f"Could not save the answer length: {problem}")
            return
        self.notify(f"Answers will be: {self.length_combo.currentText()}.")

    def answer_format(self) -> str:
        return str(self.format_combo.currentData() or DEFAULT_ANSWER_FORMAT)

    def answer_length(self) -> str:
        return str(self.length_combo.currentData() or DEFAULT_ANSWER_LENGTH)

    def set_format(self, key: str) -> None:
        index = self.format_combo.findData(key)
        if index >= 0:
            self.format_combo.setCurrentIndex(index)

    def set_length(self, key: str) -> None:
        index = self.length_combo.findData(key)
        if index >= 0:
            self.length_combo.setCurrentIndex(index)
