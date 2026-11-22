"""
The Live page's transcript half: the transcript card, typing a question by hand,
copying/exporting the transcript and rendering incoming speech.

Only the interviewer's speech is written here. Your own words are recognised -
the audio pipeline still runs - but they are never displayed, never copied and
never exported, and they can never ask a question. When automatic speaker
attribution is wrong (for example the interviewer is heard through the
microphone because there is no loopback device), the "That was the interviewer"
button re-labels your last sentence and analyses it.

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
            "The interviewer's words appear here. Start listening, or type a "
            "question below."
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

        # Automatic attribution is channel-based (system audio = interviewer,
        # microphone = you) and is right almost always. This is the escape hatch
        # for the rest: a phone call on speaker, a dead loopback device, or an
        # interviewer heard through the microphone.
        self.promote_button = QPushButton("That was the interviewer")
        self.promote_button.setEnabled(False)
        self.promote_button.setToolTip(
            "Add your last sentence to the transcript as the interviewer's words "
            "and generate an answer for it. Use it when the interviewer's voice "
            "came through the microphone instead of the system audio."
        )
        self.promote_button.clicked.connect(self._promote_candidate)
        card.add(self.promote_button, 0)
        card.add(
            muted(
                "Only the interviewer's speech is written, copied and exported. "
                "Your own answers are heard but never shown, and they cannot "
                "trigger a suggested answer."
            )
        )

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
        self._refresh_promote_button()
        self._analyse((detected or {}).get("question", text))

    def _on_partial(self, speaker: str, text: str) -> None:
        if speaker != INTERVIEWER:
            # Your own speech is never previewed either.
            self.partial_label.setText("")
            return
        cleaned = " ".join((text or "").split())
        self.partial_label.setText(f"Decoding: {cleaned}" if cleaned else "")

    def _on_transcript(self, speaker: str, text: str, start: float) -> None:
        import time as _time

        began = _time.monotonic()
        detected = self._session.add_transcript(text, speaker, start=start)
        self.monitor.record_detection(_time.monotonic() - began)
        # Redraw from the session: a fragment that was held back is replaced by
        # the complete sentence instead of being shown twice.
        self._render_transcript()
        self._refresh_promote_button()
        if detected is not None:
            self._analyse(detected["question"])

    def _refresh_promote_button(self) -> None:
        button = getattr(self, "promote_button", None)
        if button is not None:
            button.setEnabled(bool(self._session.last_candidate_text()))

    def _promote_candidate(self) -> None:
        """Re-label your last sentence as the interviewer's and analyse it."""
        result = self._session.promote_last_candidate()
        self._refresh_promote_button()
        if result is None:
            self._notify("There is no recent speech of yours to add.")
            return
        _line, detected = result
        self._render_transcript()
        self._notify("Added your last sentence as the interviewer's words.")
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
