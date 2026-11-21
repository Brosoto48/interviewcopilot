"""
Central configuration for InterviewCopilot.

Every path the application writes to is derived from ONE data directory.
Keeping this in a single place means:
  * the installer / portable build can point the app at any folder,
  * user data (resumes, job descriptions, database, settings) survives updates,
  * nothing is written next to the .exe (which may live in a read-only
    Program Files folder).

Override the data directory with the environment variable
INTERVIEWCOPILOT_DATA_DIR (the portable build uses this).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "InterviewCopilot"
APP_VERSION = "1.2.0"
PORTABLE_MARKER = "portable.txt"


def _app_folder() -> Path:
    """The folder the app runs from (the .exe folder when packaged)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _default_data_dir() -> Path:
    """Environment override -> portable marker -> user profile folder."""
    override = os.environ.get("INTERVIEWCOPILOT_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()

    # Portable build: a 'portable.txt' next to the app keeps data beside it.
    app_folder = _app_folder()
    if (app_folder / PORTABLE_MARKER).exists():
        return app_folder / "data"

    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME

    # Development on Linux/macOS.
    return Path.home() / ".local" / "share" / APP_NAME


DATA_DIR: Path = _default_data_dir()
DOCUMENTS_DIR: Path = DATA_DIR / "documents"
RESUME_DIR: Path = DOCUMENTS_DIR / "resumes"
JOB_DIR: Path = DOCUMENTS_DIR / "job_descriptions"
DB_PATH: Path = DATA_DIR / "interviewcopilot.db"
LOG_DIR: Path = DATA_DIR / "logs"

SUPPORTED_RESUME_EXTENSIONS = {".pdf", ".docx"}
SUPPORTED_JOB_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB is plenty for a resume or a JD

# Defaults written to the settings table on first run. Phase 4+ reads these.
DEFAULT_SETTINGS: dict[str, str] = {
    "ai.provider": "ollama",
    "ai.model": "qwen2.5:3b",
    "ai.ollama_host": "http://127.0.0.1:11434",
    "ai.temperature": "0.4",
    "ai.num_ctx": "4096",
    # Multilingual model by default: 'small' understands Filipino/Tagalog and
    # code-switching (Taglish) and is the same speed as small.en. An English-only
    # model (small.en, base.en, ...) cannot transcribe Tagalog at all - it guesses
    # English words - so it is only offered as a deliberate English-only choice.
    "stt.model": "small",
    "stt.compute_type": "auto",
    "stt.device": "auto",
    "stt.beam_size": "5",
    # auto = detect the language of every window (English, Filipino, Taglish).
    "stt.language": "auto",
    "audio.sample_rate": "16000",
    # Windows are cut at silence; this is the preferred window length.
    "audio.chunk_seconds": "8.0",
    "audio.block_seconds": "0.25",
    "audio.use_system_audio": "true",
    "audio.input_device": "",
    "audio.loopback_device": "",
    # How suggested answers are laid out (Live interview page selector).
    # Bullet points + medium keeps answers short enough to be usable on the spot.
    "answer.format": "bullets",
    "answer.length": "medium",
    "ui.theme": "dark",
}

# Speech models offered in Settings: value -> (label, note).
# Multilingual models come first because the app must handle English, Filipino
# and Taglish; the '.en' models are English-only and cannot do the other two.
SPEECH_MODELS: tuple[tuple[str, str], ...] = (
    ("small", "small - multilingual: English + Filipino/Taglish, best balance (default)"),
    ("base", "base - multilingual, fastest usable option on an older CPU"),
    ("medium", "medium - multilingual, more accurate Filipino, needs a fast CPU or GPU"),
    ("large-v3", "large-v3 - multilingual, most accurate, needs a GPU to keep up"),
    ("small.en", "small.en - English only (slightly faster; cannot do Filipino)"),
    ("base.en", "base.en - English only and fastest; cannot do Filipino"),
    ("tiny.en", "tiny.en - English only, least accurate, last resort"),
    ("distil-small.en", "distil-small.en - English only, near small.en accuracy"),
)

# Options for the 'Spoken language' setting. auto is the default and handles
# Taglish (a sentence that mixes both languages) without user intervention.
LANGUAGE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "Auto detect - English, Filipino and Taglish (recommended)"),
    ("en", "English only"),
    ("tl", "Filipino / Tagalog (with English technical terms)"),
)

_DEFAULT_DIRS = (DATA_DIR, DOCUMENTS_DIR, RESUME_DIR, JOB_DIR, LOG_DIR)


def ensure_directories(data_dir: Path | None = None) -> None:
    """Create the data folders if they do not exist yet (safe to call often)."""
    if data_dir is None:
        for directory in _DEFAULT_DIRS:
            directory.mkdir(parents=True, exist_ok=True)
        return

    data_dir = Path(data_dir)
    for directory in (
        data_dir,
        data_dir / "documents",
        data_dir / "documents" / "resumes",
        data_dir / "documents" / "job_descriptions",
        data_dir / "logs",
    ):
        directory.mkdir(parents=True, exist_ok=True)
