"""
Speech-to-text with faster-whisper.

faster-whisper runs Whisper models locally on the CPU with int8 quantisation.
The model is downloaded once (a few hundred MB) and then works offline.

The library is imported lazily so the rest of the app starts instantly and keeps
working when speech recognition is not installed. Tests inject a fake model, so
the transcription plumbing can be verified without downloading anything.
"""

from __future__ import annotations

from typing import Any


class TranscriptionError(RuntimeError):
    """Speech recognition is unavailable or failed (human-readable)."""


class Transcriber:
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
        model: Any | None = None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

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
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(
                f"Could not load the speech model '{self.model_size}': {exc}\n\n"
                "The first run downloads the model, which needs an internet "
                "connection. On a slow CPU try model 'base.en' or 'tiny.en'."
            ) from exc

    def transcribe_array(self, samples, language: str | None = "en") -> str:
        """Transcribe a float32 numpy array of 16 kHz mono audio."""
        self.load()
        try:
            segments, _info = self._model.transcribe(
                samples, language=language, vad_filter=True, beam_size=1
            )
            return " ".join(
                str(getattr(segment, "text", "")).strip() for segment in segments
            ).strip()
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Transcription failed: {exc}") from exc

    def transcribe_file(self, path: str, language: str | None = "en") -> str:
        self.load()
        try:
            segments, _info = self._model.transcribe(
                path, language=language, vad_filter=True, beam_size=1
            )
            return " ".join(
                str(getattr(segment, "text", "")).strip() for segment in segments
            ).strip()
        except Exception as exc:  # noqa: BLE001
            raise TranscriptionError(f"Transcription failed: {exc}") from exc
