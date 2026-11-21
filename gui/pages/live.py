"""
Live interview page.

The page is deliberately thin: it lays out the screen and wires three pieces
together, each in its own module so it can be read and tested on its own.

    live_transcript.TranscriptMixin   transcript card, manual questions, export
    live_runtime.RuntimeMixin         devices, capture worker, AI connection
    live_answer.AnswerPanel           formats, lengths, streaming answer, retry

Threads: capture runs on the worker's own threads, the answer pipeline on its
own thread, and everything reaches the screen as Qt signals - so the window
stays responsive during a long YouTube interview.

Everything is optional: without a microphone you can still type, and without
Ollama the page explains what to do instead of hanging.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from database.db import get_setting
from gui.pages.live_answer import AnswerPanel
from gui.pages.live_perf import PerformancePanel
from gui.pages.live_runtime import RuntimeMixin
from gui.pages.live_transcript import TranscriptMixin
from gui.widgets import heading, muted
from modules.answer_engine import AnswerEngine
from modules.live_session import LiveSession
from modules.performance import PerformanceMonitor


class LivePage(TranscriptMixin, RuntimeMixin, QWidget):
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

        self._audio_worker = None
        self.monitor = PerformanceMonitor()
        self._engine_cache: dict[tuple, AnswerEngine] = {}
        self._pending_options: tuple[str, str] = ("", "")
        self._pending_documents: tuple[dict, dict] = ({}, {})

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
        controls.addStretch(1)
        self.perf_button = QPushButton("Performance")
        self.perf_button.setCheckable(True)
        self.perf_button.setToolTip("Show or hide the internal performance measurements.")
        self.perf_button.toggled.connect(self._toggle_performance)
        controls.addWidget(self.perf_button)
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
        self.answer_panel = AnswerPanel(
            self._build_engine, monitor=self.monitor, notify=self._notify
        )
        splitter.addWidget(self.answer_panel)
        splitter.setSizes([480, 520])
        root.addWidget(splitter, 1)

        self.perf_panel = PerformancePanel(self.monitor, notify=self._notify)
        self.perf_panel.setVisible(False)
        root.addWidget(self.perf_panel)

        self.refresh()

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

    def _toggle_performance(self, visible: bool) -> None:
        """Show or hide the debug measurements (hidden during a normal interview)."""
        self.perf_panel.setVisible(bool(visible))
        if visible:
            self.perf_panel.refresh()

    # --------------------------------------------------------------- answers
    def _build_engine(self) -> AnswerEngine:
        """The engine for the selected resume/job, reused between questions.

        Building an engine indexes the resume and the job description, which is
        wasted work when the same documents serve the whole interview. The cache
        is keyed by the profile ids and their update stamps, so switching a
        resume or a job description mid-interview still takes effect at once.
        """
        if self._engine_factory is not None:
            return self._engine_factory()

        resume, job = self._pending_documents
        if not resume and not job:
            resume = self._selected_resume() or {}
            job = self._selected_job() or {}

        key = (
            resume.get("id"),
            resume.get("updated_at"),
            job.get("id"),
            job.get("updated_at"),
        )
        engine = self._engine_cache.get(key)
        if engine is None:
            try:
                temperature = float(get_setting("ai.temperature") or 0.4)
            except (TypeError, ValueError):
                temperature = 0.4
            try:
                num_ctx = int(get_setting("ai.num_ctx") or 4096)
            except (TypeError, ValueError):
                num_ctx = 4096
            engine = AnswerEngine(
                self._client(),
                resume_text=resume.get("text") or "",
                job_text=job.get("text") or "",
                temperature=temperature,
                num_ctx=num_ctx,
            )
            self._engine_cache[key] = engine

        # Format and length are per-answer choices, so they are applied to the
        # shared engine on every request instead of being fixed at creation.
        answer_format, answer_length = self._pending_options
        if answer_format:
            engine.set_format(answer_format)
        if answer_length:
            engine.set_length(answer_length)
        return engine

    def _analyse(self, question: str) -> None:
        """Send a complete question to the answer panel.

        The selectors and the selected documents are read here, on the UI
        thread, and handed to the worker - Qt widgets must not be touched from
        another thread, and the answer must use what the user sees right now.
        """
        cleaned = " ".join((question or "").split()).strip()
        if not cleaned:
            return
        self._pending_options = (
            self.answer_panel.answer_format(),
            self.answer_panel.answer_length(),
        )
        self._pending_documents = (
            self._selected_resume() or {},
            self._selected_job() or {},
        )
        self.answer_panel.ask(cleaned)

    # ------------------------------------------------------------- cleanup
    def shutdown(self) -> None:
        self.answer_panel.shutdown()
        # Do not hang the window for 30 s while closing, but still try to save
        # the buffered tail of the conversation.
        self._stop_listening(wait_ms=8000)

    # ---------------------------------------------------------- compatibility
    # The answer widgets moved into AnswerPanel; these keep older callers
    # (and the GUI smoke test) working without knowing that.
    @property
    def answer_box(self):
        return self.answer_panel.answer_box

    @property
    def question_label(self):
        return self.answer_panel.question_label

    @property
    def copy_button(self):
        return self.answer_panel.copy_button
