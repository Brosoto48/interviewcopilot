"""
The Live page's transcript half: the transcript card, typing a question by hand,
copying/exporting the transcript and rendering incoming speech.

Split out of ``live.py`` so each file stays small enough to review on its own.
The mixin relies on attributes the page creates (``self._session``,
``self.transcript_box``, ``self.answer_panel``, ``self.monitor``) and calls
``self._analyse`` for a detected question.
"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QWidget,
)

from gui.widgets import Card, muted, show_error
from modules.live_session import INTERVIEWER
from modules.transcript_export import export as export_transcript


class TranscriptMixin:
    """Transcript display, manual questions and transcript export."""

    def _build_transcript(self) -> QWidget:
        card = Card("Transcript")
        self.transcript_box = QPlainTextEdit()
        self.transcript_box.setReadOnly(True)
        self.transcript_box.setPlaceholderText(
            "Start listening to fill this in, or type a question below."
        )
        card.add(self.transcript_box, 1)

        # Text still being decoded: shown separately so it is never mistaken
        # for a finished sentence.
        self.partial_label = muted("")
        self.partial_label.setWordWrap(True)
        card.add(self.partial_label)

        self.progress_label = muted("Idle - nothing is being captured.")
        card.add(self.progress_label)

        transcript_actions = QHBoxLayout()
        self.copy_transcript_button = QPushButton("Copy transcript")
        self.copy_transcript_button.clicked.connect(self._copy_transcript)
        self.export_txt_button = QPushButton("Export TXT")
        self.export_txt_button.clicked.connect(lambda: self._export_transcript("txt"))
        self.export_docx_button = QPushButton("Export DOCX")
        self.export_docx_button.clicked.connect(lambda: self._export_transcript("docx"))
        transcript_actions.addWidget(self.copy_transcript_button)
        transcript_actions.addWidget(self.export_txt_button)
        transcript_actions.addWidget(self.export_docx_button)
        transcript_actions.addStretch(1)
        card.add_layout(transcript_actions)

        manual_row = QHBoxLayout()
        self.manual_edit = QLineEdit()
        self.manual_edit.setPlaceholderText("Type what the interviewer said ...")
        self.manual_edit.returnPressed.connect(self._manual_submit)
        self.manual_button = QPushButton("Analyze")
        self.manual_button.clicked.connect(self._manual_submit)
        manual_row.addWidget(self.manual_edit, 1)
        manual_row.addWidget(self.manual_button)
        card.add_layout(manual_row)
        card.add(
            muted(
                "No microphone? Type the question here - detection, retrieval and "
                "answers all work the same way."
            )
        )
        return card

    # ---------------------------------------------------------- incoming text
    def _manual_submit(self) -> None:
        text = self.manual_edit.text().strip()
        if not text:
            return
        self.manual_edit.clear()
        detected = self._session.add_transcript(text, INTERVIEWER)
        self._render_transcript()
        self._analyse((detected or {}).get("question", text))

    def _on_partial(self, speaker: str, text: str) -> None:
        label = "Interviewer" if speaker == INTERVIEWER else "You"
        cleaned = " ".join((text or "").split())
        self.partial_label.setText(f"Decoding ({label}): {cleaned}" if cleaned else "")

    def _on_transcript(self, speaker: str, text: str, start: float) -> None:
        import time as _time

        began = _time.monotonic()
        detected = self._session.add_transcript(text, speaker, start=start)
        self.monitor.record_detection(_time.monotonic() - began)
        # Redraw from the session: a fragment that was held back is replaced by
        # the complete sentence instead of being shown twice.
        self._render_transcript()
        if detected is not None:
            self._analyse(detected["question"])

    def _render_transcript(self) -> None:
        self.transcript_box.setPlainText(self._session.transcript_text())
        scrollbar = self.transcript_box.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # ----------------------------------------------------------- transcript io
    def _copy_transcript(self) -> None:
        text = self._session.transcript_text().strip()
        if not text:
            self._notify("The transcript is still empty.")
            return
        QApplication.clipboard().setText(text)
        self._notify("Transcript copied to the clipboard.")

    def _export_transcript(self, kind: str) -> None:
        if not self._session.lines:
            self._notify("There is nothing to export yet.")
            return
        default_name = f"interview_transcript_{datetime.now().strftime('%Y%m%d_%H%M')}.{kind}"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export transcript",
            default_name,
            "Word document (*.docx)" if kind == "docx" else "Text file (*.txt)",
        )
        if not path:
            return
        title = f"Interview transcript - {datetime.now().strftime('%d %b %Y %H:%M')}"
        try:
            export_transcript(path, self._session, title=title)
        except Exception as exc:  # noqa: BLE001
            show_error(self, f"Could not export the transcript:\n{exc}", "Export failed")
            return
        self._notify(f"Transcript exported to {path}")
