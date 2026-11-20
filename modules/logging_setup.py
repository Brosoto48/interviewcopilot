"""
Logging and crash reporting.

Everything is written to ``<data folder>/logs/interviewcopilot.log`` (rotated at
1 MB, three old files kept). The log never leaves the machine.

When something unexpected happens the exception is logged with its traceback, so
a bug report can include a real error instead of "it closed".
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config

LOGGER_NAME = "interviewcopilot"


def log_path() -> Path:
    return config.LOG_DIR / "interviewcopilot.log"


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Attach a rotating file handler once (safe to call more than once)."""
    config.ensure_directories()
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)

    if not any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers):
        handler = RotatingFileHandler(
            log_path(), maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)

    return logger


def install_excepthook() -> None:
    """Log unhandled exceptions instead of losing them."""
    logger = logging.getLogger(LOGGER_NAME)

    def _hook(exc_type, exc_value, exc_traceback) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.exception(
            "Unhandled exception",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

    sys.excepthook = _hook
