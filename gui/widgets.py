"""
Small reusable widgets and helpers shared by the pages.

Everything here is presentation only - no database or business logic - so the
pages stay short and readable.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


# --------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------
def heading(text: str, level: int = 1) -> QLabel:
    """A page/section heading. level 1 = page title, 2 = section title."""
    label = QLabel(text)
    label.setObjectName("H1" if level == 1 else "H2")
    label.setWordWrap(True)
    return label


def muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("Muted")
    label.setWordWrap(True)
    return label


def chip(text: str, active: bool = False) -> QLabel:
    label = QLabel(text)
    label.setObjectName("ChipActive" if active else "Chip")
    label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return label


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("Divider")
    line.setFrameShape(QFrame.Shape.HLine)
    return line


# --------------------------------------------------------------------------
# Containers
# --------------------------------------------------------------------------
class Card(QFrame):
    """A rounded panel with an optional title."""

    def __init__(self, title: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("Card")

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(18, 16, 18, 18)
        self._layout.setSpacing(10)

        if title:
            self._layout.addWidget(heading(title, level=2))

    def add(self, widget: QWidget, stretch: int = 0) -> None:
        self._layout.addWidget(widget, stretch)

    def add_layout(self, layout) -> None:
        self._layout.addLayout(layout)

    def add_stretch(self, stretch: int = 1) -> None:
        self._layout.addStretch(stretch)

    def body(self) -> QVBoxLayout:
        return self._layout


class ChipRow(QWidget):
    """A horizontal row of small labels, e.g. detected skills."""

    def __init__(self, items: Iterable[str] = (), empty_text: str = "None detected"):
        super().__init__()
        self._items = list(items)
        self._empty_text = empty_text

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._layout.addStretch(1)
        self.set_items(self._items)

    def set_items(self, items: Iterable[str]) -> None:
        self._items = list(items)
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not self._items:
            self._layout.addWidget(muted(self._empty_text))
        else:
            for text in self._items:
                self._layout.addWidget(chip(str(text)))
        self._layout.addStretch(1)


def scrollable(widget: QWidget) -> QScrollArea:
    """Wrap a widget so tall content gets a scrollbar instead of stretching."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


# --------------------------------------------------------------------------
# Dialogs
# --------------------------------------------------------------------------
def show_error(parent: QWidget | None, message: str, title: str = "Something went wrong") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(title)
    box.setText(message)
    box.exec()


def show_info(parent: QWidget | None, message: str, title: str = "InterviewCopilot") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle(title)
    box.setText(message)
    box.exec()


def confirm(parent: QWidget | None, title: str, message: str) -> bool:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setText(message)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    return box.exec() == QMessageBox.StandardButton.Yes


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def format_size(num_bytes: int | None) -> str:
    if not num_bytes:
        return "-"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def format_date(iso_text: str | None) -> str:
    """Turn a stored UTC ISO timestamp into a friendly local date string."""
    if not iso_text:
        return "-"
    try:
        stamp = datetime.fromisoformat(iso_text)
    except ValueError:
        return iso_text
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone()
    return stamp.strftime("%d %b %Y, %H:%M")


def bullets(items: Iterable[str], empty_text: str = "None detected") -> QLabel:
    """A multi-line label rendered as a simple bullet list."""
    lines = [f"\u2022  {item}" for item in items]
    label = QLabel("\n".join(lines) if lines else empty_text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if not lines:
        label.setObjectName("Muted")
    return label
