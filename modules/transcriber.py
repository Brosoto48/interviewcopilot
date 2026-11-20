"""
Speech-to-text with faster-whisper.

faster-whisper runs Whisper models locally and offline; the model is downloaded
once (a few hundred MB) and then needs no internet.

Accuracy and speed choices live here, in one place:

* ``beam_size`` 5 (instead of 1) searches a little wider - noticeably better
  punctuation and technical terms for about half a second per window.
* ``condition_on_previous_text=False`` because every window is already complete
  on its own; conditioning lets the model loop or invent text.
* ``vad_filter=False`` because ``modules.streaming.SpeechSegmenter`` already
  removes silence and ends windows at sentence boundaries. Running a second VAD
  on an 8 second window only deletes the quiet start of a question.
* ``temperature`` fallback lets the model retry a window it could not decode,
  which is what usually happens with heavy accents or crosstalk.
* The device is chosen automatically (CUDA when genuinely available, CPU
  otherwise) and can be pinned in Settings.

``initial_prompt`` carries the last sentence so company names, job titles and
technical terms stay spelled the same way across windows.

The library is imported lazily so the rest of the app starts instantly. Tests
inject a fake model, so the plumbing is verified without downloading anything.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("interviewcopilot")

# Whisper's own context is 30 s; windows longer than this lose accuracy.
MAX_WINDOW_SECONDS = 30.0


class TranscriptionError(RuntimeError):
    """Speech recognition is unavailable or failed (human-readable)."""


@dataclass
class TranscriptChunk:
    """One transcribed window."""

    text: str
    start: float = 0.0
    end: float = 0.0
    language: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


def cuda_available() -> bool:
    """True only when a CUDA device really works for CTranslate2."""
    try:
        import ctranslate2  # type: ignore

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:  # noqa: BLE001 - missing package or no driver
        return False


def resolve_device(device: str | None) -> tuple[str, str]:
    """Map a requested device to a concrete (device, compute_type) pair.

    ``auto`` prefers CUDA, ``cuda`` is honoured when available and otherwise
    falls back to a CPU build instead of crashing on a machine without a GPU.
    """
    wanted = (device or "auto").strip().lower()
    if wanted in ("auto", "cuda", "gpu"):
        if cuda_available():
            return "cuda", "float16"
        if wanted == "cuda":
            logger.warning("CUDA was requested but no GPU is usable; falling back to CPU (int8).")
        return "cpu", "int8"
    return "cpu", "int8"


class Transcriber:
    def __init__(
        self,
        model_size: str = "small.en",
        device: str = "auto",
        compute_type: str | None = None,
        model: Any | None = None,
        cpu_threads: int = 0,
        beam_size: int = 5,
        language: str = "en",
    ):
        self.model_size = model_size
        self.requested_device = device or "auto"
        self.device, auto_compute = resolve_device(self.requested_device)
        # An explicit compute type wins ('auto' keeps the device-appropriate one).
        chosen_compute = (compute_type or "").strip().lower()
        self.compute_type = auto_compute if chosen_compute in ("", "auto") else chosen_compute
        self.cpu_threads = int(cpu_threads or 0)
        self.beam_size = max(int(beam_size or 1), 1)
        self.language = language or "en"
        self._model = model
        self._warmed_up = False
        self.last_info: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def description(self) -> str:
        return f"{self.model_size} on {self.device} ({self.compute_type})"

    # ------------------------------------------------------------------ model
    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(
                "Speech recognition needs the 'faster-whisper' package.\n"
                "Install it with:  py -m pip install faster-whisper\n"
                f"Details: {exc}"
            ) from exc

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                num_workers=1,
            )
        except Exception as exc:  # noqa: BLE001
            if self.device != "cpu":
                # A broken CUDA install must never stop the app.
                logger.warning("Could not load the model on %s (%s); retrying on CPU.", self.device, exc)
                self.device, self.compute_type = "cpu", "int8"
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                        cpu_threads=self.cpu_threads,
                        num_workers=1,
                    )
                    return
                except Exception as cpu_exc:  # noqa: BLE001
                    exc = cpu_exc
            raise TranscriptionError(
                f"Could not load the speech model '{self.model_size}': {exc}\n\n"
                "The first run downloads the model, which needs an internet "
                "connection. On a slow CPU try model 'base.en' or 'tiny.en'."
            ) from exc

    def warmup(self) -> None:
        """Run one tiny window so the first real question is not slowed down.

        The first call into CTranslate2 builds kernels and allocates its
        workspace; without this, the first chunk of an interview arrives several
        seconds late while the model warms up.
        """
        if self._warmed_up or self._model is None:
            return
        try:
            import numpy as np

            silence = np.zeros(int(16000 * 0.6), dtype="float32")
            self.transcribe_array(silence, initial_prompt=None)
            self._warmed_up = True
            logger.info("Speech model warmed up: %s", self.description)
        except Exception as exc:  # noqa: BLE001 - warmup must never be fatal
            logger.info("Speech model warmup skipped: %s", exc)

    # ------------------------------------------------------------------ audio
    def _options(self, language: str | None, initial_prompt: str | None) -> dict:
        return {
            "language": self.language if language is None else language,
            "task": "transcribe",
            "beam_size": self.beam_size,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "initial_prompt": initial_prompt or None,
            "without_timestamps": True,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
            "temperature": [0.0, 0.2, 0.4],
        }

    def transcribe_array(
        self,
        samples,
        language: str | None = "en",
        initial_prompt: str | None = None,
    ) -> str:
        """Transcribe a float32 numpy array of 16 kHz mono audio."""
        self.load()
        try:
            segments, info = self._model.transcribe(
                samples, **self._options(language, initial_prompt)
            )
            self._remember_info(info)
            text = " ".join(
                str(getattr(segment, "text", "")).strip() for segment in segments
            ).strip()
            from modules.streaming import clean_transcript_text

            return clean_transcript_text(text)
        except TranscriptionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Transcription failed: {exc}") from exc

    def transcribe_window(self, window, initial_prompt: str | None = None) -> TranscriptChunk:
        """Transcribe a ``streaming.Window`` and keep its timeline position."""
        text = self.transcribe_array(
            window.samples, language=None, initial_prompt=initial_prompt
        )
        return TranscriptChunk(
            text=text,
            start=float(getattr(window, "start", 0.0)),
            end=float(getattr(window, "end", 0.0)),
            language=str(self.last_info.get("language", "") or ""),
        )

    def transcribe_file(self, path: str, language: str | None = "en") -> str:
        self.load()
        try:
            segments, info = self._model.transcribe(path, **self._options(language, None))
            self._remember_info(info)
            text = " ".join(
                str(getattr(segment, "text", "")).strip() for segment in segments
            ).strip()
            from modules.streaming import clean_transcript_text

            return clean_transcript_text(text)
        except TranscriptionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Transcription failed: {exc}") from exc

    def _remember_info(self, info) -> None:
        self.last_info = {
            "language": getattr(info, "language", ""),
            "language_probability": getattr(info, "language_probability", 0.0),
            "duration": getattr(info, "duration", 0.0),
            "duration_after_vad": getattr(info, "duration_after_vad", 0.0),
        }
