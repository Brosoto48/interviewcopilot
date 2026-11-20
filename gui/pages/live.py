"""
Live interview page.

Left: the transcript (finalised lines with timestamps) plus a line showing what
is being decoded right now, and a box to type a question by hand.
Right: the detected question, the streaming suggested answer, the answer format
selector and the resume/job excerpts the answer was built from.

Audio and the AI both run on background threads, so the window never freezes:
capture threads fill a queue, one worker transcribes complete sentences, and
tokens arrive as Qt signals.

Everything is optional - without a microphone you can still type, and without
Ollama the page explains what to do instead of hanging.
"""

from __future__ import annotations

import threading
from datetime import datetime

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from database.db import get_setting, set_setting
from gui.audio_worker import AudioWorker
from gui.widgets import Card, heading, muted, show_error, show_info
from gui.workers import run_task
from modules.answer_engine import ANSWER_FORMATS, DEFAULT_ANSWER_FORMAT, AnswerEngine
from modules.live_session import INTERVIEWER, LiveSession
from modules.ollama_client import OllamaClient
from modules.streaming import format_timestamp
from modules.transcript_export import export as export_transcript


class _AnswerSignals(QObject):
    token = Signal(str)
    done = Signal(str)
    failed = Signal(str)


def _as_bool(value: str | None, default: bool = True) -> bool:
    text = (value or "").strip().lower()
    if not text:
        return default
    return text in ("1", "true", "yes", "on")


class LivePage(QWidget):
    def __init__(
        self,
        resume_manager,
        job_manager,
        engine_factory=None,
        session: LiveSession | None = None,
        notify=None,
    ):
        super().__init__()
        self.resumes = resume_manager
        self.jobs = job_manager
        self._engine_factory = engine_factory
        self._session = session or LiveSession()
        self._notify = notify or (lambda message: None)

        self._audio_worker: AudioWorker | None = None
        self._answer_stop: threading.Event | None = None
        self._pending_sources: list = []
        self._answering = False

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(heading("Live interview"))
        titles.addWidget(
            muted("Listen, detect the question, and get a grounded answer you can say out loud.")
        )
        header.addLayout(titles, 1)
        self.capture_chip = QLabel("IDLE")
        self.capture_chip.setObjectName("Chip")
        self.capture_chip.setToolTip("Transcription state")
        header.addWidget(self.capture_chip, 0, Qt.AlignmentFlag.AlignTop)
        self.ai_chip = QLabel("AI: not checked")
        self.ai_chip.setObjectName("Chip")
        header.addWidget(self.ai_chip, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        controls = QHBoxLayout()
        controls.addWidget(muted("Resume"), 0)
        self.resume_combo = QComboBox()
        self.resume_combo.setMinimumWidth(180)
        controls.addWidget(self.resume_combo)
        controls.addWidget(muted("Job"), 0)
        self.job_combo = QComboBox()
        self.job_combo.setMinimumWidth(180)
        controls.addWidget(self.job_combo)
        controls.addWidget(muted("Answers as"), 0)
        self.format_combo = QComboBox()
        self.format_combo.setMinimumWidth(210)
        for key, spec in ANSWER_FORMATS.items():
            self.format_combo.addItem(spec["label"], key)
        self.format_combo.setToolTip(
            "How the suggested answer is written. It is sent to the AI with every question."
        )
        self.format_combo.currentIndexChanged.connect(lambda *_: self._save_format())
        controls.addWidget(self.format_combo)
        controls.addStretch(1)
        self.test_audio_button = QPushButton("Test audio")
        self.test_audio_button.clicked.connect(self._test_audio)
        controls.addWidget(self.test_audio_button)
        self.check_button = QPushButton("Check AI")
        self.check_button.clicked.connect(self.check_ai)
        controls.addWidget(self.check_button)
        self.start_button = QPushButton("Start listening")
        self.start_button.setProperty("variant", "primary")
        self.start_button.clicked.connect(self._start_listening)
        controls.addWidget(self.start_button)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop_listening)
        controls.addWidget(self.stop_button)
        root.addLayout(controls)

        self.audio_status = muted("Audio: not started")
        root.addWidget(self.audio_status)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_transcript())
        splitter.addWidget(self._build_answer())
        splitter.setSizes([480, 520])
        root.addWidget(splitter, 1)

        self.refresh()

    # ------------------------------------------------------------------ UI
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

    def _build_answer(self) -> QWidget:
        card = Card("Suggested answer")
        self.question_label = QLabel("No question detected yet")
        self.question_label.setObjectName("H2")
        self.question_label.setWordWrap(True)
        card.add(self.question_label)

        self.answer_box = QPlainTextEdit()
        self.answer_box.setReadOnly(True)
        self.answer_box.setPlaceholderText(
            "The answer appears here, streamed from the local model."
        )
        card.add(self.answer_box, 1)

        actions = QHBoxLayout()
        self.copy_button = QPushButton("Copy answer")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self._copy_answer)
        self.cancel_button = QPushButton("Stop answer")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._stop_answer)
        actions.addWidget(self.copy_button)
        actions.addWidget(self.cancel_button)
        actions.addStretch(1)
        card.add_layout(actions)

        card.add(muted("Sources used"))
        self.sources_list = QListWidget()
        self.sources_list.setMaximumHeight(110)
        card.add(self.sources_list)
        return card

    # -------------------------------------------------------------- refresh
    def refresh(self) -> None:
        resume_id = self.resume_combo.currentData()
        self.resume_combo.blockSignals(True)
        self.resume_combo.clear()
        active_id = None
        for profile in self.resumes.list_resumes():
            self.resume_combo.addItem(profile["name"], profile["id"])
            if profile.get("is_active"):
                active_id = profile["id"]
        index = self.resume_combo.findData(resume_id if resume_id is not None else active_id)
        self.resume_combo.setCurrentIndex(index if index >= 0 else -1)
        self.resume_combo.blockSignals(False)

        job_id = self.job_combo.currentData()
        self.job_combo.blockSignals(True)
        self.job_combo.clear()
        self.job_combo.addItem("No job description", None)
        for job in self.jobs.list_jobs():
            label = job["title"] + (f" - {job['company']}" if job.get("company") else "")
            self.job_combo.addItem(label, job["id"])
        index = self.job_combo.findData(job_id)
        self.job_combo.setCurrentIndex(index if index >= 0 else 0)
        self.job_combo.blockSignals(False)

        self._load_format()

    def _load_format(self) -> None:
        try:
            value = get_setting("answer.format") or DEFAULT_ANSWER_FORMAT
        except Exception:  # noqa: BLE001 - settings are optional here
            value = DEFAULT_ANSWER_FORMAT
        index = self.format_combo.findData(value)
        self.format_combo.blockSignals(True)
        self.format_combo.setCurrentIndex(index if index >= 0 else 0)
        self.format_combo.blockSignals(False)

    def _save_format(self) -> None:
        key = self.format_combo.currentData() or DEFAULT_ANSWER_FORMAT
        try:
            set_setting("answer.format", str(key))
        except Exception as exc:  # noqa: BLE001
            self._notify(f"Could not save the answer format: {exc}")
            return
        self._notify(f"Answers will be written as: {self.format_combo.currentText()}.")

    def answer_format(self) -> str:
        return str(self.format_combo.currentData() or DEFAULT_ANSWER_FORMAT)

    # ------------------------------------------------------------- AI state
    def _client(self) -> OllamaClient:
        return OllamaClient(
            host=get_setting("ai.ollama_host") or "http://127.0.0.1:11434",
            model=get_setting("ai.model") or "qwen2.5:3b",
        )

    def check_ai(self) -> None:
        if self._engine_factory is not None:
            self.ai_chip.setText("AI: test engine")
            return
        self.ai_chip.setText("AI: checking ...")
        client = self._client()

        def work():
            return client.list_models(), client.model

        run_task(self, work, on_success=self._ai_online, on_error=self._ai_offline)

    def _ai_online(self, result) -> None:
        models, model = result
        installed = any(
            name == model or name.startswith(model + ":") for name in models
        )
        if installed:
            self.ai_chip.setText(f"AI: {model} ready")
        else:
            self.ai_chip.setText("AI: model missing")
            self._notify(
                f"Ollama is running but '{model}' is not installed. Open Settings > "
                "Download model."
            )

    def _ai_offline(self, message: str) -> None:
        self.ai_chip.setText("AI: offline")
        self._notify("Ollama is not reachable. Open Settings to check the address.")

    # -------------------------------------------------------------- helpers
    def _selected_resume(self) -> dict | None:
        resume_id = self.resume_combo.currentData()
        return self.resumes.get_resume(int(resume_id)) if resume_id is not None else None

    def _selected_job(self) -> dict | None:
        job_id = self.job_combo.currentData()
        return self.jobs.get_job(int(job_id)) if job_id is not None else None

    def _build_engine(self) -> AnswerEngine:
        if self._engine_factory is not None:
            return self._engine_factory()

        resume = self._selected_resume() or {}
        job = self._selected_job() or {}
        try:
            temperature = float(get_setting("ai.temperature") or 0.4)
        except ValueError:
            temperature = 0.4
        try:
            num_ctx = int(get_setting("ai.num_ctx") or 4096)
        except ValueError:
            num_ctx = 4096

        return AnswerEngine(
            self._client(),
            resume_text=resume.get("text") or "",
            job_text=job.get("text") or "",
            temperature=temperature,
            num_ctx=num_ctx,
            answer_format=self.answer_format(),
        )

    # -------------------------------------------------------------- actions
    def _manual_submit(self) -> None:
        text = self.manual_edit.text().strip()
        if not text:
            return
        self.manual_edit.clear()
        detected = self._session.add_transcript(text, INTERVIEWER)
        self._render_transcript()
        self._analyse((detected or {}).get("question", text))

    def _analyse(self, question: str) -> None:
        question = (question or "").strip()
        if not question:
            return
        self.question_label.setText(question)
        self.answer_box.clear()
        self.sources_list.clear()
        self.copy_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._answering = True
        self._answer_stop = threading.Event()
        self._notify("Generating an answer ...")

        signals = _AnswerSignals(self)
        signals.token.connect(self._append_answer)
        signals.done.connect(self._answer_done)
        signals.failed.connect(self._answer_failed)
        stop_event = self._answer_stop

        def work():
            engine = self._build_engine()
            answer = engine.suggest(
                question, on_token=signals.token.emit, stop_event=stop_event
            )
            self._pending_sources = engine.sources(question)
            return answer

        run_task(
            self,
            work,
            on_success=lambda _answer: signals.done.emit(_answer),
            on_error=lambda message: signals.failed.emit(message),
        )

    def _append_answer(self, piece: str) -> None:
        cursor = self.answer_box.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(piece)
        self.answer_box.setTextCursor(cursor)
        self.answer_box.ensureCursorVisible()

    def _answer_done(self, answer: str) -> None:
        if not answer and not self.answer_box.toPlainText().strip():
            self.answer_box.setPlainText(
                "The model returned an empty answer. Try again, or check the model in Settings."
            )
        self.sources_list.clear()
        for chunk in self._pending_sources:
            self.sources_list.addItem(f"[{chunk.label}] {chunk.text[:160]}")
        self.copy_button.setEnabled(bool(self.answer_box.toPlainText().strip()))
        self.cancel_button.setEnabled(False)
        self._answering = False
        self._notify("Answer ready.")

    def _answer_failed(self, message: str) -> None:
        self.answer_box.setPlainText(message)
        self.cancel_button.setEnabled(False)
        self._answering = False
        self._notify("Could not generate an answer.")
        self.ai_chip.setText("AI: problem")

    def _stop_answer(self) -> None:
        if self._answer_stop is not None:
            self._answer_stop.set()
        self.cancel_button.setEnabled(False)
        self._notify("Stopped generating; partial answer kept.")

    def _copy_answer(self) -> None:
        text = self.answer_box.toPlainText().strip()
        if text:
            QApplication.clipboard().setText(text)
            self._notify("Answer copied to the clipboard.")

    # ---------------------------------------------------------- transcript io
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

    # -------------------------------------------------------------- audio
    def _device_setting(self, key: str) -> int | None:
        """Device numbers are optional; an empty or bad value means 'use default'."""
        try:
            value = str(get_setting(key) or "").strip()
        except Exception:  # noqa: BLE001
            return None
        if not value:
            return None
        try:
            return int(value)
        except ValueError:
            return None

    def _number_setting(self, key: str, default, kind=float):  # noqa: ANN001, ANN201
        """Read a numeric setting without crashing on a typo."""
        try:
            return kind(get_setting(key) or default)
        except (TypeError, ValueError):
            return default

    def _test_audio(self) -> None:
        """Record two seconds from each source and report what actually happened."""
        self.test_audio_button.setEnabled(False)
        self.audio_status.setText("Audio: testing microphone and system audio for 2 seconds ...")

        def work():
            from modules.audio_capture import probe_audio

            return probe_audio(2.0)

        run_task(
            self,
            work,
            on_success=self._test_audio_done,
            on_error=self._test_audio_failed,
        )

    def _test_audio_done(self, report: dict) -> None:
        self.test_audio_button.setEnabled(True)

        def line(name: str, result: dict, hint: str) -> str:
            if result.get("ok"):
                peak = float(result.get("peak") or 0.0)
                level = "silent" if peak < 0.005 else f"peak {peak:.2f}"
                return f"{name}: {result.get('device', '')} - {level}. {hint}"
            return f"{name}: FAILED - {result.get('error', 'unknown error')}"

        summary = "\n\n".join(
            [
                line("Microphone", report.get("microphone", {}), "Speak during the test."),
                line(
                    "System audio",
                    report.get("system", {}),
                    "Play a video during the test.",
                ),
            ]
        )
        self.audio_status.setText(summary.replace("\n\n", "  |  "))
        show_info(self, summary, "Audio test")

    def _test_audio_failed(self, message: str) -> None:
        self.test_audio_button.setEnabled(True)
        self.audio_status.setText(f"Audio: test failed - {message}")
        show_error(self, message, "Audio test failed")

    def _start_listening(self) -> None:
        if self._audio_worker is not None and self._audio_worker.isRunning():
            return

        self._session.clear()
        self.transcript_box.clear()
        self.partial_label.setText("")
        self._audio_worker = AudioWorker(
            use_system_audio=_as_bool(get_setting("audio.use_system_audio")),
            model_size=get_setting("stt.model") or "small.en",
            compute_type=get_setting("stt.compute_type") or "auto",
            device=get_setting("stt.device") or "auto",
            beam_size=self._number_setting("stt.beam_size", 5, int),
            language=get_setting("stt.language") or "en",
            mic_index=self._device_setting("audio.input_device"),
            loopback_index=self._device_setting("audio.loopback_device"),
            block_seconds=self._number_setting("audio.block_seconds", 0.25, float),
        )
        self._audio_worker.transcript.connect(self._on_transcript)
        self._audio_worker.partial.connect(self._on_partial)
        self._audio_worker.failed.connect(self._on_audio_failed)
        self._audio_worker.status.connect(self._on_audio_status)
        self._audio_worker.stats.connect(self._on_stats)
        self._audio_worker.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.capture_chip.setText("STARTING")
        self.audio_status.setText(
            "Audio: starting - audio is already being buffered while the speech model loads."
        )
        self._notify("Listening. Buffered audio is transcribed as soon as the model is ready.")

    def _on_audio_status(self, message: str) -> None:
        self.audio_status.setText(f"Audio: {message}")

    def _stop_listening(self, wait_ms: int = 30000) -> None:
        worker = self._audio_worker
        if worker is not None:
            self.audio_status.setText("Audio: finishing the buffered audio ...")
            worker.stop()
            # Saving buffered speech matters more than stopping instantly, so we
            # wait for the tail instead of killing the thread. A thread that is
            # still running is kept referenced, never garbage collected alive.
            if worker.wait(wait_ms):
                self._audio_worker = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.capture_chip.setText("STOPPED")
        self.partial_label.setText("")
        self.audio_status.setText("Audio: stopped")
        self._notify("Stopped listening.")

    def _on_partial(self, speaker: str, text: str) -> None:
        label = "Interviewer" if speaker == INTERVIEWER else "You"
        cleaned = " ".join((text or "").split())
        self.partial_label.setText(f"Decoding ({label}): {cleaned}" if cleaned else "")

    def _on_stats(self, stats: dict) -> None:
        state = str(stats.get("state") or "IDLE")
        self.capture_chip.setText(state)
        backlog = float(stats.get("backlog_seconds") or 0.0)
        factor = float(stats.get("realtime_factor") or 0.0)
        buffered = float(stats.get("buffered_seconds") or 0.0)
        dropped = float(stats.get("dropped_seconds") or 0.0)
        parts = [
            f"Transcribed {format_timestamp(stats.get('processed_seconds'))} of audio",
            f"{factor:.1f}x realtime" if factor else "measuring speed",
            f"{backlog:.0f}s waiting in the queue",
            f"{buffered:.1f}s being recorded",
        ]
        if dropped:
            parts.append(f"{dropped:.0f}s could not be transcribed")
        self.progress_label.setText("  |  ".join(parts))
        self.capture_chip.setToolTip(
            "LIVE = keeping up, PROCESSING = slightly behind, "
            "FALLING BEHIND = audio is being kept but text will lag. "
            "Choose a smaller speech model in Settings if this persists."
        )

    def _on_transcript(self, speaker: str, text: str, start: float) -> None:
        detected = self._session.add_transcript(text, speaker, start=start)
        # Redraw from the session: a fragment that was held back is replaced by
        # the complete sentence instead of being shown twice.
        self._render_transcript()
        if detected is not None:
            self._analyse(detected["question"])

    def _render_transcript(self) -> None:
        self.transcript_box.setPlainText(self._session.transcript_text())
        scrollbar = self.transcript_box.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _on_audio_failed(self, message: str) -> None:
        self._stop_listening(wait_ms=5000)
        self.capture_chip.setText("STOPPED")
        self.audio_status.setText(f"Audio: {message.splitlines()[0]}")
        show_error(self, message, "Audio stopped")

    # ------------------------------------------------------------- cleanup
    def shutdown(self) -> None:
        self._stop_answer()
        # Do not hang the window for 30 s while closing, but still try to save
        # the buffered tail of the conversation.
        self._stop_listening(wait_ms=8000)
