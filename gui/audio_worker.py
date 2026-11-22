"""
Background pipeline that turns live audio into transcript lines.

Architecture (this is the fix for "slow, missing words, falling behind"):

    microphone thread -> SpeechSegmenter(candidate)  -> queue (never drops)
    loopback thread   -> SpeechSegmenter(interviewer) -> queue (never drops)
    this thread       -> Transcriber -> text -> Qt signals

Why it is built this way:

* Capture runs on its own thread(s), so recording never waits for the model.
  The old version transcribed inside the same loop that read audio, which is
  why audio was silently thrown away whenever a chunk took longer than it took
  to record.
* The segmenters cut audio at real silence, so the recogniser receives complete
  utterances of 5-14 seconds instead of one-second slivers. That is both faster
  (far fewer encoder passes) and much more accurate (the model sees whole
  sentences).
* Windows are queued without a size limit that would discard audio. If the
  machine cannot keep up, the backlog grows and the UI says "FALLING BEHIND";
  lost audio is reported instead of hidden.
* Windows from the interviewer (system audio) are transcribed before your own
  microphone windows. Your speech is not shown and cannot ask a question, so it
  must never make the interviewer's text wait behind it.
* Each window is stitched onto the previous one with an overlap-aware merge, so
  a word split by a cut appears once, in order.
* ``initial_prompt`` repeats the tail of the last sentence, which keeps names
  such as "Power BI", "Snowflake" or a company name spelled consistently.

Nothing here touches widgets; results arrive as Qt signals on the UI thread.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

from PySide6.QtCore import QThread, Signal

from modules.streaming import (
    PaceTracker,
    SpeechSegmenter,
    Window,
    backlog_seconds,
    clean_transcript_text,
    merge_overlapping_text,
)
from modules.transcriber import Transcriber, TranscriptionError

logger = logging.getLogger("interviewcopilot")

# How much audio we are willing to hold while the CPU catches up. One hour is
# far more than any interview; beyond it we would risk exhausting memory.
MAX_BACKLOG_WINDOWS = 400


class AudioWorker(QThread):
    transcript = Signal(str, str, float)  # speaker, final text, start seconds
    partial = Signal(str, str)  # speaker, text still being decoded
    failed = Signal(str)
    status = Signal(str)  # friendly one-line progress / device information
    stats = Signal(object)  # dict: backlog, realtime factor, state, ...

    def __init__(
        self,
        use_system_audio: bool = True,
        model_size: str = "small",
        compute_type: str | None = None,
        device: str = "auto",
        mic_index: int | None = None,
        loopback_index: int | None = None,
        block_seconds: float = 0.25,
        beam_size: int = 5,
        language: str = "auto",
        hotwords: list[str] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.use_system_audio = use_system_audio
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.mic_index = mic_index
        self.loopback_index = loopback_index
        self.block_seconds = max(float(block_seconds), 0.05)
        self.beam_size = int(beam_size)
        self.language = language
        self.hotwords = list(hotwords or [])

        self._stop = threading.Event()
        # Two queues, so interviewer audio is always served first. The
        # candidate's own words are only kept for the manual speaker correction.
        self._windows: dict[str, queue.Queue] = {
            "interviewer": queue.Queue(),
            "candidate": queue.Queue(),
        }
        self._lock = threading.Lock()
        self._segmenters = {
            "interviewer": SpeechSegmenter(),
            "candidate": SpeechSegmenter(),
        }
        self._last_text = {"interviewer": "", "candidate": ""}
        self._last_audio_at = {"interviewer": 0.0, "candidate": 0.0}
        self._stalled = {"interviewer": False, "candidate": False}
        self._dropped_seconds = 0.0
        self._dropped_windows = 0
        self._pace = PaceTracker()
        self.transcriber: Transcriber | None = None
        self.dropped_seconds = 0.0
        self._model_failed = False
        self._started_at = 0.0
        self._mic = None
        self._last_mic_status = ""

    # ------------------------------------------------------------------ API
    def stop(self) -> None:
        """Ask the pipeline to finish. Remaining audio is transcribed, not lost."""
        self._stop.set()

    @property
    def backlog_windows(self) -> int:
        return sum(store.qsize() for store in self._windows.values())

    # -------------------------------------------------------------- capture
    def _ingest(self, speaker: str, samples) -> None:  # noqa: ANN001
        """Called on a capture thread: segment and queue. Never blocks long."""
        try:
            with self._lock:
                segmenter = self._segmenters[speaker]
                windows = segmenter.feed(samples)
            self._last_audio_at[speaker] = time.monotonic()
            if self._stalled[speaker]:
                self._stalled[speaker] = False
            for window in windows:
                self._enqueue(speaker, window)
        except Exception as exc:  # noqa: BLE001 - never raise on the audio thread
            logger.warning("Could not buffer %s audio: %s", speaker, exc)

    def _flush_segmenters(self) -> None:
        for speaker, segmenter in self._segmenters.items():
            try:
                with self._lock:
                    windows = segmenter.flush()
            except Exception:  # noqa: BLE001
                windows = []
            for window in windows:
                self._enqueue(speaker, window)

    def _enqueue(self, speaker: str, window: Window) -> None:
        target = self._windows[speaker]
        if self.backlog_windows >= MAX_BACKLOG_WINDOWS:
            # Honest last resort: report it rather than pretend nothing happened.
            try:
                target.get_nowait()
            except queue.Empty:
                pass
            self._dropped_windows += 1
            self._dropped_seconds += window.duration
            self.dropped_seconds = self._dropped_seconds
            if self._dropped_windows in (1, 10, 50) or self._dropped_windows % 100 == 0:
                self.status.emit(
                    f"Audio buffer is full: {self._dropped_windows} window(s) "
                    f"({self._dropped_seconds:.0f}s) could not be transcribed. "
                    "Switch to a smaller speech model in Settings."
                )
        target.put((speaker, window))

    # ------------------------------------------------------------------ run
    def run(self) -> None:  # noqa: C901 - a pipeline, kept linear on purpose
        try:
            from modules.audio_capture import (
                AudioUnavailable,
                CaptureConfig,
                MicrophoneSource,
                SystemAudioSource,
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return

        config = CaptureConfig(sample_rate=16000, block_seconds=self.block_seconds)
        mic = MicrophoneSource(
            lambda data: self._ingest("candidate", data),
            device=self.mic_index,
            config=config,
        )
        system = None
        if self.use_system_audio:
            system = SystemAudioSource(
                lambda data: self._ingest("interviewer", data),
                device_index=self.loopback_index,
                config=config,
                on_error=lambda message: self.status.emit(message),
            )

        started: list = []
        try:
            # Capture first: audio recorded while the model loads is buffered,
            # not lost. This is the main reason the start of a call was missing.
            self._mic = mic
            self._started_at = time.monotonic()
            try:
                mic.start()
                started.append(mic)
                self.status.emit(f"Microphone: {mic.device_name}")
            except AudioUnavailable as exc:
                self.status.emit(f"Microphone not used: {exc}")

            if system is not None:
                try:
                    system.start()
                    started.append(system)
                    self.status.emit(f"Interviewer audio: {system.device_name}")
                except AudioUnavailable as exc:
                    self.status.emit(f"System audio not used: {exc}")
                    system = None

            if not started:
                self.failed.emit(
                    "Neither the microphone nor the system audio could be opened, "
                    "so there is nothing to transcribe.\n\n"
                    "You can still type the question in the box on the left."
                )
                return

            self.status.emit(f"Loading the speech model ({self.model_size}) ...")
            self.transcriber = Transcriber(
                model_size=self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                beam_size=self.beam_size,
                language=self.language,
                hotwords=self.hotwords or None,
            )
            self.transcriber.load()
            if self.transcriber.model_note:
                # Never let the language/model mismatch stay invisible.
                self.status.emit(self.transcriber.model_note)
            self.transcriber.warmup()
            self.status.emit(f"Listening - speech model ready ({self.transcriber.description}).")

            self._consume(system)
        except TranscriptionError as exc:
            self.failed.emit(str(exc))
        except AudioUnavailable as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Audio pipeline stopped unexpectedly")
            self.failed.emit(f"Audio capture stopped unexpectedly: {exc}")
        finally:
            for source in started:
                try:
                    source.stop()
                except Exception:  # noqa: BLE001
                    pass

    # --------------------------------------------------------------- consume
    def _consume(self, system) -> None:  # noqa: ANN001
        last_stats = 0.0
        restarts = 0
        while not self._stop.is_set() and not self._model_failed:
            try:
                speaker, window = self._next_window(0.2)
            except queue.Empty:
                restarts = self._maybe_restart(system, restarts)
                self._publish_stats(last_stats)
                continue

            self._transcribe(speaker, window)

            # Drain whatever else is already waiting before reporting progress.
            while not self._queues_empty():
                try:
                    speaker, window = self._next_window(0.0)
                except queue.Empty:
                    break
                self._transcribe(speaker, window)

            self._publish_stats(last_stats, force=True)
            last_stats = time.monotonic()

        if self._model_failed:
            # The recogniser is broken; re-transcribing the backlog would only
            # fail again, and the thread must end so the window can close.
            self.status.emit("Speech recognition stopped; audio capture ended.")
            return

        # Stop pressed: keep every buffered word.
        self.status.emit("Finishing the last seconds of audio ...")
        self._flush_segmenters()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                speaker, window = self._next_window(0.2)
            except queue.Empty:
                break
            self._transcribe(speaker, window)
        self._flush_segmenters()
        self._publish_stats(0.0, force=True)

    # ------------------------------------------------------------- scheduling
    def _queues_empty(self) -> bool:
        return all(store.empty() for store in self._windows.values())

    def _next_window(self, timeout: float) -> tuple[str, Window]:
        """The next window to transcribe: the interviewer always goes first.

        Your own speech is never displayed, so transcribing it while the
        interviewer is talking would only add latency to the text that matters.
        Candidate windows are still transcribed (that is what makes the manual
        "that was the interviewer" correction possible), but only when nothing
        from the interviewer is waiting.
        """
        interviewer = self._windows["interviewer"]
        if interviewer.empty():
            try:
                return self._windows["candidate"].get_nowait()
            except queue.Empty:
                pass
        return interviewer.get(timeout=timeout)

    def _maybe_restart(self, system, restarts: int) -> int:  # noqa: ANN001
        """Recover when the loopback device disappears (Bluetooth reconnect, ...).

        Returns the number of consecutive failed attempts so the UI is not
        spammed with the same message.
        """
        if system is None or self._stop.is_set():
            return restarts
        # A device that never reported audio yet is starting up, not broken.
        if getattr(system, "is_running", True):
            return 0 if restarts else restarts
        if restarts >= 3:
            return restarts
        self.status.emit(
            "Interviewer audio stopped unexpectedly - trying to reconnect "
            f"(attempt {restarts + 1} of 3) ..."
        )
        try:
            system.start()
        except Exception as exc:  # noqa: BLE001
            logger.info("Loopback restart failed: %s", exc)
            return restarts + 1
        return 0

    def _transcribe(self, speaker: str, window: Window) -> None:
        transcriber = self.transcriber
        if transcriber is None:
            return

        prompt = self._last_text[speaker][-220:] or None
        started_at = time.monotonic()
        try:
            text = transcriber.transcribe_array(
                window.samples, language=None, initial_prompt=prompt
            )
        except TranscriptionError as exc:
            self._model_failed = True
            self.failed.emit(str(exc))
            return

        self._pace.add(window.duration)
        elapsed = time.monotonic() - started_at
        logger.info(
            "Transcribed %.1fs of %s audio in %.2fs (rtf %.2f)",
            window.duration,
            speaker,
            elapsed,
            (window.duration / elapsed) if elapsed > 0 else 0.0,
        )

        cleaned = clean_transcript_text(text)
        if not cleaned:
            return

        previous = self._last_text[speaker]
        merged = merge_overlapping_text(previous, cleaned)
        # Only the new part is emitted; the UI keeps the earlier line.
        new_part = merged[len(previous):].strip() if merged.startswith(previous) else merged
        if not new_part:
            self.partial.emit(speaker, "")
            return

        self._last_text[speaker] = merged[-2000:]
        self.partial.emit(speaker, "")
        self.transcript.emit(speaker, new_part, float(window.start))

    # ----------------------------------------------------------------- stats
    def _publish_stats(self, last_stats: float, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - last_stats) < 1.5:
            self._check_stalled(now)
            return

        waiting = self.backlog_windows
        backlog = backlog_seconds(waiting, 8.0)
        self.stats.emit(
            {
                "state": self._pace.state(backlog),
                "backlog_seconds": backlog,
                "backlog_windows": waiting,
                "realtime_factor": self._pace.realtime_factor,
                "processed_seconds": self._pace.processed,
                "buffered_seconds": sum(
                    segmenter.buffered_seconds for segmenter in self._segmenters.values()
                ),
                "dropped_seconds": self._dropped_seconds,
                "model": self.transcriber.description if self.transcriber else "",
            }
        )
        self._check_stalled(now)

    def _check_stalled(self, now: float) -> None:
        """Warn once per source when a running device stops delivering audio."""
        mic = self._mic
        if mic is not None:
            status = str(getattr(mic, "last_status", "") or "")
            if status and status != self._last_mic_status:
                self._last_mic_status = status
                self.status.emit(f"Microphone warning: {status}")

        # A device that never delivered anything is not a pause - it is broken.
        if self._started_at and (now - self._started_at) > 6.0:
            for speaker, stamp in self._last_audio_at.items():
                if stamp == 0.0 and not self._stalled[speaker]:
                    self._stalled[speaker] = True
                    source = "speakers" if speaker == "interviewer" else "microphone"
                    self.status.emit(
                        f"No audio has arrived from the {source} yet. "
                        "Open Settings, refresh the device list and test the audio."
                    )

        for speaker, stamp in self._last_audio_at.items():
            if stamp == 0.0 or self._stalled[speaker]:
                continue
            if now - stamp > 5.0:
                self._stalled[speaker] = True
                if speaker == "interviewer":
                    self.status.emit(
                        "No audio from the speakers for 5 seconds. If the interview "
                        "is still playing, check the 'Interviewer audio' device and "
                        "click Test audio."
                    )
                else:
                    self.status.emit(
                        "No audio from the microphone for 5 seconds (that is normal "
                        "when you are not speaking)."
                    )
