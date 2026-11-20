"""
Audio capture: microphone (your voice) and system audio (the interviewer).

Two optional libraries are used, imported only when you actually start listening:

    sounddevice  - microphone input, cross-platform
    soundcard    - Windows WASAPI loopback (records what the PC plays)

If either is missing, or the machine has no usable device (headless build
machines, for example), start() raises ``AudioUnavailable`` with an explanation.
The rest of the app keeps working - you can still type a question by hand on the
Live interview page.

Blocks are handed to a callback as float32 numpy arrays. The callback runs on
the audio thread, so it must be quick: put the samples in a queue and let a
worker transcribe them.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

BlockCallback = Callable[[object], None]


class AudioUnavailable(RuntimeError):
    """Audio capture cannot start (already human-readable)."""


@dataclass
class CaptureConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_seconds: float = 1.0

    @property
    def block_frames(self) -> int:
        return max(int(self.sample_rate * self.block_seconds), 1)


def _import_sounddevice():
    try:
        import sounddevice  # type: ignore
    except Exception as exc:  # noqa: BLE001 - ImportError or PortAudio load error
        raise AudioUnavailable(
            "Microphone capture needs the 'sounddevice' package.\n"
            "Install it with:  py -m pip install sounddevice\n"
            f"Details: {exc}"
        ) from exc
    return sounddevice


def _import_soundcard():
    try:
        import soundcard  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise AudioUnavailable(
            "System audio capture needs the 'soundcard' package.\n"
            "Install it with:  py -m pip install soundcard\n"
            f"Details: {exc}"
        ) from exc
    return soundcard


def list_input_devices() -> list[dict]:
    """Microphones available to sounddevice."""
    sounddevice = _import_sounddevice()
    devices = sounddevice.query_devices()
    result = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) > 0:
            result.append(
                {
                    "index": index,
                    "name": str(device.get("name", f"Input {index}")),
                    "channels": int(device["max_input_channels"]),
                }
            )
    return result


def list_loopback_devices() -> list[dict]:
    """Speakers/loopback devices available to soundcard (Windows system audio)."""
    soundcard = _import_soundcard()
    microphones = soundcard.all_microphones(include_loopback=True)
    result = []
    for index, microphone in enumerate(microphones):
        result.append(
            {
                "index": index,
                "name": str(microphone.name),
                "loopback": bool(getattr(microphone, "isloopback", False)),
            }
        )
    return result


class MicrophoneSource:
    """Records the default (or chosen) microphone in fixed-size blocks."""

    def __init__(
        self,
        on_block: BlockCallback,
        device: int | None = None,
        config: CaptureConfig | None = None,
    ):
        self.on_block = on_block
        self.device = device
        self.config = config or CaptureConfig()
        self.last_status = ""
        self._stream = None

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None:
            return
        sounddevice = _import_sounddevice()
        try:
            self._stream = sounddevice.InputStream(
                samplerate=self.config.sample_rate,
                channels=self.config.channels,
                dtype="float32",
                blocksize=self.config.block_frames,
                device=self.device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001
            self._stream = None
            raise AudioUnavailable(
                f"Could not open the microphone: {exc}\n\n"
                "Check Windows Settings > Privacy > Microphone, and that a "
                "microphone is plugged in."
            ) from exc

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            self.last_status = str(status)
        try:
            self.on_block(indata.copy())
        except Exception:  # noqa: BLE001 - never raise on the audio thread
            pass

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                pass


class SystemAudioSource:
    """Records what the computer plays (the interviewer's voice)."""

    def __init__(
        self,
        on_block: BlockCallback,
        device_index: int | None = None,
        config: CaptureConfig | None = None,
    ):
        self.on_block = on_block
        self.device_index = device_index
        self.config = config or CaptureConfig()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.last_status = ""

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        soundcard = _import_soundcard()
        microphones = soundcard.all_microphones(include_loopback=True)
        if not microphones:
            raise AudioUnavailable(
                "No loopback device was found. On Windows, system audio capture "
                "needs an output device that is currently playing."
            )
        index = self.device_index if self.device_index is not None else 0
        if index < 0 or index >= len(microphones):
            raise AudioUnavailable("The selected system audio device no longer exists.")
        microphone = microphones[index]

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(microphone,), name="system-audio", daemon=True
        )
        self._thread.start()

    def _loop(self, microphone) -> None:  # noqa: ANN001
        try:
            with microphone.recorder(
                samplerate=self.config.sample_rate, channels=2
            ) as recorder:
                while not self._stop.is_set():
                    data = recorder.record(numframes=self.config.block_frames)
                    self.on_block(data)
        except Exception as exc:  # noqa: BLE001 - report, do not crash the app
            self.last_status = str(exc)
            self._thread = None

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)
