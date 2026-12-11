"""
Module: logging_config.py

Purpose:
    Configures centralized application logging for console and file output.

Main responsibilities:
    - Create the log directory if it does not exist.
    - Format log messages with timestamps, severity levels, and module names.
    - Provide a helper function to retrieve module-specific loggers.

Important functions:
    - setup_logging: Initializes root logging handlers (console + rotating file).
    - get_logger: Returns a named `logging.Logger` instance.

Used by:
    - `app.py` at application startup.
    - Backend and UI modules to record diagnostic events and errors.

Inputs / Outputs:
    - Receives log level and optional log file path.
    - Outputs formatted log entries to stdout and `logs/app.log`.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = "logs",
    log_file: str = "app.log",
) -> logging.Logger:
    """
    Configure application-wide logging to console and optionally a log file.

    Args:
        level: Logging level name such as 'INFO', 'DEBUG', or 'WARNING'.
        log_dir: Directory where log files will be saved. Pass None to disable
            file logging (useful in isolated unit tests).
        log_file: Name of the log file inside `log_dir`.

    Returns:
        The configured root `logging.Logger` instance.
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear existing handlers so repeated calls (e.g. in tests) do not duplicate lines.
    if root_logger.handlers:
        root_logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler so developers can see progress in the terminal.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler with rotation so log files never grow unbounded.
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path / log_file,
            maxBytes=2 * 1024 * 1024,  # 2 MB per file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger for a specific module.

    Args:
        name: Usually `__name__` of the calling module.

    Returns:
        A `logging.Logger` instance.
    """
    return logging.getLogger(name)
