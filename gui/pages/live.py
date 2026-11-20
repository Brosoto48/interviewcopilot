"""
Live interview page.

Left: the transcript, plus a box where you can type a question by hand (useful
before the audio side is set up, and for testing).
Right: the detected question, the streaming suggested answer and the resume/job
excerpts the answer was built from.

Audio and the AI both run on background threads; tokens arrive as Qt signals.
Everything is optional - without a microphone you can still type, and without
Ollama the page explains what to do instead of hanging.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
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

from database.db import get_setting
from gui.audio_worker import AudioWorker
from gui.widgets import Card, heading, muted, show_error, show_info
from gui.workers import run_task
from modules.answer_engine import AnswerEngine
from modules.live_session import CANDIDATE, INTERVIEWER, LiveSession
from modules.ollama_client import OllamaClient


class _AnswerSignals(QObject):
    token = Signal(str)
    done = Signal(str)
    failed = Signal(str)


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
        self.ai_chip = QLabel("AI: not checked")
        self.ai_chip.setObjectName("Chip")
        header.addWidget(self.ai_chip, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        controls = QHBoxLayout()
        controls.addWidget(muted("Resume"), 0)
        self.resume_combo = QComboBox()
        self.resume_combo.setMinimumWidth(200)
        controls.addWidget(self.resume_combo)
        controls.addWidget(muted("Job"), 0)
        self.job_combo = QComboBox()
        self.job_combo.setMinimumWidth(220)
        controls.addWidget(self.job_combo)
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
        )

    # -------------------------------------------------------------- actions
    def _manual_submit(self) -> None:
        text = self.manual_edit.text().strip()
        if not text:
            return
        self.manual_edit.clear()
        detected = self._session.add_transcript(text, INTERVIEWER)
        self._append_transcript(INTERVIEWER, text)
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
        self._audio_worker = AudioWorker(
            use_system_audio=(get_setting("audio.use_system_audio") or "true").lower()
            in ("1", "true", "yes", "on"),
            model_size=get_setting("stt.model") or "base.en",
            compute_type=get_setting("stt.compute_type") or "int8",
            device=get_setting("stt.device") or "cpu",
            mic_index=self._device_setting("audio.input_device"),
            loopback_index=self._device_setting("audio.loopback_device"),
        )
        self._audio_worker.transcript.connect(self._on_transcript)
        self._audio_worker.failed.connect(self._on_audio_failed)
        self._audio_worker.status.connect(self._on_audio_status)
        self._audio_worker.start()

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.audio_status.setText(
            "Audio: starting - the speech model loads first, which can take a minute."
        )
        self._notify(
            "Listening. The first transcription starts once the speech model has loaded."
        )

    def _on_audio_status(self, message: str) -> None:
        self.audio_status.setText(f"Audio: {message}")

    def _stop_listening(self) -> None:
        if self._audio_worker is not None:
            self._audio_worker.stop()
            self._audio_worker.wait(3000)
            self._audio_worker = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.audio_status.setText("Audio: stopped")
        self._notify("Stopped listening.")

    def _on_transcript(self, speaker: str, text: str) -> None:
        self._append_transcript(speaker, text)
        detected = self._session.add_transcript(text, speaker)
        if detected is not None:
            self._analyse(detected["question"])

    def _append_transcript(self, speaker: str, text: str) -> None:
        label = "Interviewer" if speaker == INTERVIEWER else "You"
        existing = self.transcript_box.toPlainText()
        prefix = "\n" if existing else ""
        self.transcript_box.setPlainText(f"{existing}{prefix}{label}: {text}")
        self.transcript_box.verticalScrollBar().setValue(
            self.transcript_box.verticalScrollBar().maximum()
        )

    def _on_audio_failed(self, message: str) -> None:
        self._stop_listening()
        self.audio_status.setText(f"Audio: {message.splitlines()[0]}")
        show_error(self, message, "Audio stopped")

    # ------------------------------------------------------------- cleanup
    def shutdown(self) -> None:
        self._stop_answer()
        self._stop_listening()
