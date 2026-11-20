"""
Audio capture: microphone (your voice) and system audio (the interviewer).

Two optional libraries are used, imported only when you actually start listening:

    sounddevice  - microphone input, cross-platform
    soundcard    - Windows WASAPI loopback (records what the PC plays)

If either is missing, or the machine has no usable device (headless build
machines, for example), start() raises ``AudioUnavailable`` with an explanation.
The rest of the app keeps working - you can still type a question by hand on the
Live interview page.

Blocks are handed to a callback as float32 mono numpy arrays at 16 kHz. The
callback runs on the audio thread, so it must be quick: put the samples in a
queue and let a worker transcribe them.

Windows notes:

* WASAPI loopback needs an *active* playback device; playing silence at 16 kHz
  is not always supported, so every source tries the requested rate first and
  then 48000/44100 Hz, downmixing and resampling to 16 kHz itself.
* Several devices can be listed as "loopback"; ``pick_loopback_index`` chooses
  the one that belongs to the current default speaker, not simply the first
  device in the list.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger("interviewcopilot")

BlockCallback = Callable[[object], None]
ErrorCallback = Callable[[str], None]

TARGET_RATE = 16000
FALLBACK_RATES = (48000, 44100)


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


def _rates(config: CaptureConfig) -> list[int]:
    wanted = [int(config.sample_rate)]
    for rate in FALLBACK_RATES:
        if rate not in wanted:
            wanted.append(rate)
    return wanted


def to_mono_16k(data, source_rate: int):  # noqa: ANN001, ANN201
    """Downmix to mono and resample to 16 kHz (what the speech model expects)."""
    try:
        import numpy as np
    except Exception:  # noqa: BLE001 - numpy is a hard dependency in practice
        return data

    samples = np.asarray(data, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if samples.size == 0 or source_rate == TARGET_RATE:
        return samples

    duration = samples.shape[0] / float(source_rate)
    count = max(int(round(duration * TARGET_RATE)), 1)
    source_time = np.linspace(0.0, duration, samples.shape[0], endpoint=False)
    target_time = np.linspace(0.0, duration, count, endpoint=False)
    return np.interp(target_time, source_time, samples).astype("float32")


def _peak(data) -> float:  # noqa: ANN001
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        return 0.0
    samples = np.asarray(data, dtype="float32")
    if samples.size == 0:
        return 0.0
    return float(np.abs(samples).max())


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


def pick_loopback_index() -> int | None:
    """Index of the loopback device that belongs to the current default speaker.

    ``all_microphones(include_loopback=True)`` mixes real microphones and
    loopback devices, so index 0 is not reliably the speakers. Prefer the
    loopback whose name matches the default speaker, then any loopback.
    """
    soundcard = _import_soundcard()
    microphones = list(soundcard.all_microphones(include_loopback=True))
    if not microphones:
        return None

    loopbacks = [
        (index, microphone)
        for index, microphone in enumerate(microphones)
        if getattr(microphone, "isloopback", False)
    ]

    try:
        speaker_name = str(soundcard.default_speaker().name)
    except Exception:  # noqa: BLE001 - no default speaker is a normal failure
        speaker_name = ""

    if speaker_name:
        for index, microphone in loopbacks:
            if str(getattr(microphone, "name", "")) == speaker_name:
                return index

    if loopbacks:
        return loopbacks[0][0]
    return None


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
        self.device_name = ""
        self.samplerate = self.config.sample_rate
        self._stream = None

    @property
    def is_running(self) -> bool:
        return self._stream is not None

    def _make_callback(self, rate: int):
        def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
            if status:
                self.last_status = str(status)
            try:
                self.on_block(to_mono_16k(indata.copy(), rate))
            except Exception:  # noqa: BLE001 - never raise on the audio thread
                pass

        return callback

    def start(self) -> None:
        if self._stream is not None:
            return
        sounddevice = _import_sounddevice()
        last_error: Exception | None = None
        for rate in _rates(self.config):
            try:
                self._stream = sounddevice.InputStream(
                    samplerate=rate,
                    channels=self.config.channels,
                    dtype="float32",
                    blocksize=max(int(rate * self.config.block_seconds), 1),
                    device=self.device,
                    callback=self._make_callback(rate),
                )
                self._stream.start()
                self.samplerate = rate
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self._stream = None

        if self._stream is None:
            raise AudioUnavailable(
                f"Could not open the microphone: {last_error or 'no input device'}\n\n"
                "Check Windows Settings > Privacy > Microphone, and that a "
                "microphone is plugged in."
            )

        try:
            info = sounddevice.query_devices(self.device)
            self.device_name = str(info.get("name", "microphone"))
        except Exception:  # noqa: BLE001
            self.device_name = "default microphone"
        logger.info("Microphone opened: %s at %s Hz", self.device_name, self.samplerate)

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
        on_error: ErrorCallback | None = None,
    ):
        self.on_block = on_block
        self.device_index = device_index
        self.config = config or CaptureConfig()
        self.on_error = on_error
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.last_status = ""
        self.device_name = ""
        self.samplerate = self.config.sample_rate

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _resolve_microphone(self):  # noqa: ANN202
        soundcard = _import_soundcard()
        microphones = list(soundcard.all_microphones(include_loopback=True))
        if not microphones:
            raise AudioUnavailable(
                "No audio output device was found. Windows system audio capture "
                "needs an active playback device (speakers or headphones)."
            )
        index = self.device_index
        if index is None:
            index = pick_loopback_index()
        if index is None:
            raise AudioUnavailable(
                "No loopback device is available for the current speakers. "
                "Pick a different default playback device in Windows and retry."
            )
        if index < 0 or index >= len(microphones):
            raise AudioUnavailable("The selected system audio device no longer exists.")
        return microphones[index]

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        microphone = self._resolve_microphone()
        self.device_name = str(getattr(microphone, "name", "system audio"))
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(microphone,), name="system-audio", daemon=True
        )
        self._thread.start()

    def _loop(self, microphone) -> None:  # noqa: ANN001
        last_error: Exception | None = None
        for rate in _rates(self.config):
            try:
                with microphone.recorder(samplerate=rate, channels=2) as recorder:
                    frames = max(int(rate * self.config.block_seconds), 1)
                    self.samplerate = rate
                    logger.info("System audio recording from %s at %s Hz", self.device_name, rate)
                    while not self._stop.is_set():
                        data = recorder.record(numframes=frames)
                        self.on_block(to_mono_16k(data, rate))
                return
            except Exception as exc:  # noqa: BLE001 - report, do not crash the app
                last_error = exc
                if self._stop.is_set():
                    return

        message = (
            f"System audio capture from '{self.device_name}' failed: {last_error}\n\n"
            "Try a different default playback device in Windows, or a wired/USB "
            "headset instead of a Bluetooth one."
        )
        self.last_status = message
        self._thread = None
        logger.warning(message)
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2.0)


def probe_audio(seconds: float = 2.0) -> dict:
    """Record a short sample from both sources and report device names and levels.

    Never raises: every problem is described in the returned dictionary. Used by
    the "Test audio" button so a silent microphone or a dead loopback device is
    visible without guessing.
    """
    report: dict[str, dict] = {
        "microphone": {"ok": False, "device": "", "peak": 0.0, "error": ""},
        "system": {"ok": False, "device": "", "peak": 0.0, "error": ""},
    }
    seconds = max(float(seconds), 0.5)

    try:
        sounddevice = _import_sounddevice()
        info = sounddevice.query_devices(None, "input")
        report["microphone"]["device"] = str(info.get("name", "default microphone"))
        rate = int(info.get("default_samplerate") or 16000)
        data = sounddevice.rec(
            int(rate * seconds), samplerate=rate, channels=1, dtype="float32"
        )
        sounddevice.wait()
        report["microphone"].update(ok=True, peak=_peak(data))
    except Exception as exc:  # noqa: BLE001
        report["microphone"]["error"] = str(exc).strip() or exc.__class__.__name__

    try:
        soundcard = _import_soundcard()
        microphones = list(soundcard.all_microphones(include_loopback=True))
        index = pick_loopback_index()
        if index is None or index >= len(microphones):
            raise AudioUnavailable("no loopback device for the default speakers")
        microphone = microphones[index]
        report["system"]["device"] = str(getattr(microphone, "name", "system audio"))
        last_error: Exception | None = None
        for rate in (TARGET_RATE, *FALLBACK_RATES):
            try:
                with microphone.recorder(samplerate=rate, channels=2) as recorder:
                    data = recorder.record(numframes=int(rate * seconds))
                report["system"].update(ok=True, peak=_peak(data))
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
        if not report["system"]["ok"]:
            report["system"]["error"] = str(last_error).strip() or "capture failed"
    except Exception as exc:  # noqa: BLE001
        report["system"]["error"] = str(exc).strip() or exc.__class__.__name__

    return report
