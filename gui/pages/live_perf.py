"""
Optional performance panel for the Live interview page.

Hidden during a normal interview (the "Performance" button shows it). It exists
to answer one question with numbers: where did the delay come from - the audio
queue, the speech model, question detection, or the AI request?
"""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.widgets import Card
from modules.performance import PerformanceMonitor


class PerformancePanel(QWidget):
    """Debug view: per-stage timings, failures, retries, CPU and RAM."""

    def __init__(self, monitor: PerformanceMonitor, notify=None):
        super().__init__()
        self.monitor = monitor
        self._notify = notify or (lambda message: None)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        card = Card("Performance (debug)")
        layout.addWidget(card)

        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumHeight(150)
        font = self.view.font()
        font.setFamily("Consolas")
        self.view.setFont(font)
        card.add(self.view, 1)

        buttons = QHBoxLayout()
        refresh = QPushButton("Refresh now")
        refresh.clicked.connect(self.refresh)
        reset = QPushButton("Reset counters")
        reset.clicked.connect(self._reset)
        copy = QPushButton("Copy report")
        copy.clicked.connect(self._copy)
        buttons.addWidget(refresh)
        buttons.addWidget(reset)
        buttons.addWidget(copy)
        buttons.addStretch(1)
        card.add_layout(buttons)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(2000)
        self.refresh()

    def refresh(self) -> None:
        try:
            self.view.setPlainText(self.monitor.report())
        except Exception as exc:  # noqa: BLE001 - a debug panel must not crash anything
            self.view.setPlainText(f"Performance data unavailable: {exc}")

    def _reset(self) -> None:
        self.monitor.reset()
        self.refresh()
        self._notify("Performance counters reset.")

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.view.toPlainText())
        self._notify("Performance report copied to the clipboard.")
