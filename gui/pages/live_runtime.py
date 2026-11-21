"""
The Live page's runtime half: devices, the audio worker and the AI connection.

Split out of ``live.py`` so each file stays small enough to review on its own:
this module knows how to start/stop capture, test the devices, report the
worker's stats and talk to Ollama; the page itself only builds the screen.

It is a mixin: it relies on attributes the page creates (``self.resume_combo``,
``self.capture_chip``, ``self.monitor``, ...) and on ``run_task`` to keep the UI
responsive. Nothing here blocks the interface.
"""

from __future__ import annotations

from database.db import get_setting
from gui.audio_worker import AudioWorker
from gui.widgets import show_error, show_info
from gui.workers import run_task
from modules.live_session import INTERVIEWER
from modules.ollama_client import OllamaClient
from modules.streaming import format_timestamp


def as_bool(value: str | None, default: bool = True) -> bool:
    """Read a stored boolean without crashing on a strange value."""
    text = (value or "").strip().lower()
    if not text:
        return default
    return text in ("1", "true", "yes", "on")


class RuntimeMixin:
    """Audio devices, the capture worker and the AI connection."""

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
            models = client.list_models()
            # Load the model now rather than when the first question arrives.
            return models, client.model, client.preload()

        run_task(self, work, on_success=self._ai_online, on_error=self._ai_offline)

    def _ai_online(self, result) -> None:
        models, model, preloaded = result[:3] if len(result) >= 3 else (*result, False)
        installed = any(
            name == model or name.startswith(model + ":") for name in models
        )
        if installed:
            self.ai_chip.setText(f"AI: {model} ready" + (" (loaded)" if preloaded else ""))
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
        self.audio_status.setText(
            "Audio: testing microphone and system audio for 2 seconds ..."
        )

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

    # ---------------------------------------------------------------- audio
    def _hotwords(self) -> list[str]:
        """Decoding hints from the selected resume (tool names, acronyms).

        A hint can only bias spelling; it can never add a word to the
        transcript, so it is safe to feed the candidate's own vocabulary to the
        recogniser.
        """
        from modules.transcriber import extract_hotwords

        resume = self._selected_resume() or {}
        return extract_hotwords(str(resume.get("text") or ""))

    def _start_listening(self) -> None:
        if self._audio_worker is not None and self._audio_worker.isRunning():
            return

        self._session.clear()
        self.transcript_box.clear()
        self.partial_label.setText("")
        self._audio_worker = AudioWorker(
            use_system_audio=as_bool(get_setting("audio.use_system_audio")),
            model_size=get_setting("stt.model") or "small",
            compute_type=get_setting("stt.compute_type") or "auto",
            device=get_setting("stt.device") or "auto",
            beam_size=self._number_setting("stt.beam_size", 5, int),
            language=get_setting("stt.language") or "auto",
            hotwords=self._hotwords(),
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
            # wait for the tail instead of killing the thread.
            if worker.wait(wait_ms):
                self._audio_worker = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.capture_chip.setText("STOPPED")
        self.partial_label.setText("")
        self.audio_status.setText("Audio: stopped")
        self._notify("Stopped listening.")

    def _on_audio_failed(self, message: str) -> None:
        self._stop_listening(wait_ms=5000)
        self.capture_chip.setText("STOPPED")
        self.audio_status.setText(f"Audio: {message.splitlines()[0]}")
        show_error(self, message, "Audio stopped")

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
        self.monitor.set_state(state)
        self.monitor.set_backlog(backlog)
        self.monitor.set_dropped(dropped)
        self.capture_chip.setToolTip(
            "LIVE = keeping up, PROCESSING = slightly behind, "
            "FALLING BEHIND = audio is being kept but text will lag. "
            "Choose a smaller speech model in Settings if this persists."
        )
