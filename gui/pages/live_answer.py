"""
The suggested-answer card: format and length selectors, streaming answer, retry.

This is separated from `live.py` so the interview screen stays readable and so
the answer behaviour can be reasoned about on its own:

* the selectors are part of the live interface, so they can be changed during
  an interview - they are read again for every question, never baked in;
* generation runs through `AnswerPipeline`, which cancels the previous request
  when a new question arrives and refuses to show an outdated answer;
* every token carries its request id, so a late token from a cancelled request
  is dropped instead of overwriting the answer on screen;
* the performance panel shows where the time goes (and stays hidden during a
  normal interview).
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from gui.pages.live_prefs import AnswerPreferenceMixin
from gui.widgets import Card, muted
from modules.answer_pipeline import AnswerPipeline
from modules.performance import PerformanceMonitor


class _Signals(QObject):
    token = Signal(int, str)
    done = Signal(int, str)
    failed = Signal(int, str)
    status = Signal(int, str)


class AnswerPanel(AnswerPreferenceMixin, QWidget):
    """Question, streaming answer, format/length selectors and a retry button."""

    def __init__(self, engine_provider, monitor: PerformanceMonitor | None = None, notify=None):
        super().__init__()
        self.engine_provider = engine_provider
        self.monitor = monitor or PerformanceMonitor()
        self._notify = notify or (lambda message: None)
        self.notify = self._notify

        self._signals = _Signals(self)
        self._signals.token.connect(self._append)
        self._signals.done.connect(self._finished)
        self._signals.failed.connect(self._failed)
        self._signals.status.connect(self._status)

        self.pipeline = AnswerPipeline(engine_provider, monitor=self.monitor)
        self._request_id = 0
        self._question = ""
        self._started_at = 0.0
        self._sources: list = []
        self._has_answer = False

        card = Card("Suggested answer")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(card)

        card.add_layout(self._build_selectors())

        question_row = QHBoxLayout()
        self.question_label = QLabel("No question detected yet")
        self.question_label.setObjectName("H2")
        self.question_label.setWordWrap(True)
        question_row.addWidget(self.question_label, 1)
        self.status_chip = QLabel("IDLE")
        self.status_chip.setObjectName("Chip")
        question_row.addWidget(self.status_chip, 0, Qt.AlignmentFlag.AlignTop)
        card.add_layout(question_row)

        self.answer_box = QPlainTextEdit()
        self.answer_box.setReadOnly(True)
        self.answer_box.setPlaceholderText(
            "The answer appears here as the local model writes it."
        )
        card.add(self.answer_box, 1)

        actions = QHBoxLayout()
        self.copy_button = QPushButton("Copy answer")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self._copy)
        self.retry_button = QPushButton("Retry")
        self.retry_button.setEnabled(False)
        self.retry_button.setToolTip("Ask the AI again for the same question.")
        self.retry_button.clicked.connect(self.retry)
        self.cancel_button = QPushButton("Stop answer")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        actions.addWidget(self.copy_button)
        actions.addWidget(self.retry_button)
        actions.addWidget(self.cancel_button)
        actions.addStretch(1)
        card.add_layout(actions)

        card.add(muted("Sources used"))
        self.sources_list = QListWidget()
        self.sources_list.setMaximumHeight(110)
        card.add(self.sources_list)


    # ------------------------------------------------------------------- ask
    def ask(self, question: str) -> None:
        cleaned = " ".join((question or "").split()).strip()
        if not cleaned:
            return

        self._question = cleaned
        self._started_at = time.monotonic()
        self.question_label.setText(cleaned)
        self.answer_box.clear()
        self.sources_list.clear()
        self._sources = []
        self._has_answer = False
        self.copy_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.retry_button.setEnabled(False)
        self.status_chip.setText("QUEUED")

        request_id = self.pipeline.submit(
            cleaned,
            on_token=self._signals.token.emit,
            on_done=self._signals.done.emit,
            on_error=self._signals.failed.emit,
            on_status=self._signals.status.emit,
            detected_at=self._started_at,
        )
        if request_id is None:
            self.status_chip.setText("DUPLICATE")
            self._notify("That question was already asked, so no new answer was generated.")
            self.cancel_button.setEnabled(False)
            return
        self._request_id = int(request_id)

    def retry(self) -> None:
        request_id = self.pipeline.retry()
        if request_id is None:
            self._notify("There is no question to retry yet.")
            return
        self._request_id = int(request_id)
        self._started_at = time.monotonic()
        self.answer_box.clear()
        self.retry_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.status_chip.setText("RETRYING")
        self._notify("Retrying the AI request ...")

    def cancel(self) -> None:
        self.pipeline.cancel()
        self.cancel_button.setEnabled(False)
        self.status_chip.setText("STOPPED")
        self._notify("Stopped generating; the partial answer is kept.")

    def shutdown(self) -> None:
        self.pipeline.stop(timeout=1.5)

    # -------------------------------------------------------------- callbacks
    def _is_current(self, request_id: int) -> bool:
        return int(request_id) == self._request_id

    def _append(self, request_id: int, piece: str) -> None:
        if not self._is_current(request_id):
            return
        if not piece:
            return
        self._has_answer = True
        self.status_chip.setText("STREAMING")
        cursor = self.answer_box.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(piece)
        self.answer_box.setTextCursor(cursor)
        self.answer_box.ensureCursorVisible()

    def _status(self, request_id: int, message: str) -> None:
        if self._is_current(request_id):
            self.status_chip.setText(message.replace(" ...", "").upper())

    def _finished(self, request_id: int, answer: str) -> None:
        if not self._is_current(request_id):
            return
        elapsed = max(time.monotonic() - self._started_at, 0.0)
        final_text = (answer or "").strip()
        current_text = self.answer_box.toPlainText().strip()
        if final_text and final_text != current_text:
            # The engine removes any coaching/commentary sentence at the end, so
            # the final text is authoritative even when it differs from the
            # streamed tokens (that is the one place where they can differ).
            self.answer_box.setPlainText(final_text)
        elif not current_text:
            self.answer_box.setPlainText(
                "The model returned an empty answer. Press Retry, or check the "
                "model in Settings."
            )
        self.status_chip.setText(f"READY {elapsed:.1f}s")
        self.cancel_button.setEnabled(False)
        self.retry_button.setEnabled(True)
        self.copy_button.setEnabled(bool(self.answer_box.toPlainText().strip()))
        self._load_sources()
        self._notify(f"Answer ready in {elapsed:.1f}s.")

    def _load_sources(self) -> None:
        try:
            engine = self.engine_provider()
            chunks = engine.sources(self._question)
        except Exception:  # noqa: BLE001 - sources are a bonus, never a failure
            chunks = []
        self._sources = list(chunks or [])
        self.sources_list.clear()
        for chunk in self._sources:
            self.sources_list.addItem(f"[{chunk.label}] {chunk.text[:160]}")

    def _failed(self, request_id: int, message: str) -> None:
        if not self._is_current(request_id):
            return
        if not self.answer_box.toPlainText().strip():
            self.answer_box.setPlainText(message)
        self.status_chip.setText("FAILED")
        self.cancel_button.setEnabled(False)
        self.retry_button.setEnabled(True)
        self.copy_button.setEnabled(True)
        self._notify("Could not generate an answer. Press Retry to try again.")

    # ---------------------------------------------------------------- helpers
    def _copy(self) -> None:
        text = self.answer_box.toPlainText().strip()
        if text:
            QApplication.clipboard().setText(text)
            self._notify("Answer copied to the clipboard.")

    def answer_text(self) -> str:
        return self.answer_box.toPlainText()

    def is_streaming(self) -> bool:
        return self.cancel_button.isEnabled()
