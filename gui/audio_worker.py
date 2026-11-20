"""
Background thread that records audio and turns it into transcript lines.

Two sources feed one queue:

    microphone   -> speaker "candidate"  (your voice)
    loopback     -> speaker "interviewer" (the call's audio)

Each block is transcribed with faster-whisper and emitted as a Qt signal, which
Qt delivers on the UI thread. Nothing here touches widgets, so the window stays
responsive even while the model is running.

If audio or the speech model is unavailable, ``failed`` carries a readable
message and the thread ends cleanly.
"""

from __future__ import annotations

import queue
import threading

from PySide6.QtCore import QThread, Signal

from modules.transcriber import Transcriber, TranscriptionError


class AudioWorker(QThread):
    transcript = Signal(str, str)  # speaker, text
    failed = Signal(str)
    status = Signal(str)  # friendly one-line progress / device information

    def __init__(
        self,
        use_system_audio: bool = True,
        model_size: str = "base.en",
        compute_type: str = "int8",
        device: str = "cpu",
        mic_index: int | None = None,
        loopback_index: int | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.use_system_audio = use_system_audio
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.mic_index = mic_index
        self.loopback_index = loopback_index
        self._stop = threading.Event()
        self._blocks: queue.Queue = queue.Queue(maxsize=64)

    # ------------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    def _push(self, speaker: str, data) -> None:  # noqa: ANN001
        try:
            if self._blocks.full():
                try:
                    self._blocks.get_nowait()
                except queue.Empty:
                    pass
            self._blocks.put_nowait((speaker, data))
        except Exception:  # noqa: BLE001 - audio thread must never raise
            pass

    # ------------------------------------------------------------------
    def run(self) -> None:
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

        transcriber = Transcriber(
            model_size=self.model_size, device=self.device, compute_type=self.compute_type
        )
        try:
            transcriber.load()
        except TranscriptionError as exc:
            self.failed.emit(str(exc))
            return

        config = CaptureConfig(sample_rate=16000, block_seconds=1.0)
        mic = MicrophoneSource(
            lambda data: self._push("candidate", data),
            device=self.mic_index,
            config=config,
        )
        system = None
        if self.use_system_audio:
            try:
                system = SystemAudioSource(
                    lambda data: self._push("interviewer", data),
                    device_index=self.loopback_index,
                    config=config,
                    on_error=lambda message: self.status.emit(message),
                )
            except AudioUnavailable as exc:
                self.status.emit(f"System audio unavailable: {exc}")
                system = None

        started = []
        try:
            # Each source is optional: a desktop with no microphone must still be
            # able to transcribe the interviewer, and vice versa.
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

            while not self._stop.is_set():
                try:
                    speaker, samples = self._blocks.get(timeout=0.4)
                except queue.Empty:
                    continue
                try:
                    text = transcriber.transcribe_array(samples)
                except TranscriptionError as exc:
                    self.failed.emit(str(exc))
                    break
                if text:
                    self.transcript.emit(speaker, text)
        except AudioUnavailable as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"Audio capture stopped unexpectedly: {exc}")
        finally:
            for source in started:
                try:
                    source.stop()
                except Exception:  # noqa: BLE001
                    pass
