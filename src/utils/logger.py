"""Structured logging utility for Himalayan Lake Ice Phenology ML pipeline."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JSONFormatter(logging.Formatter):
    """Formats log records as structured JSON strings."""

    def format(self, record: logging.LogRecord) -> str:
        log_payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "logger": record.name,
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "filename": record.filename,
            "line": record.lineno,
            "func_name": record.funcName,
        }

        if record.exc_info:
            log_payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_payload)


def setup_logger(
    name: str = "lake_ice_phenology",
    log_file: Path | str | None = None,
    level: int | str = logging.INFO,
    json_format: bool = False,
) -> logging.Logger:
    """Create and configure a structured logger.

    Args:
        name: Name of the logger instance.
        log_file: Optional file path to persist log messages.
        level: Logging level (e.g., logging.INFO, "DEBUG").
        json_format: Whether to output logs in structured JSON format.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(level)

    # Avoid adding duplicate handlers if logger was previously configured
    if logger.hasHandlers():
        logger.handlers.clear()

    # Formatter setup
    if json_format:
        formatter: logging.Formatter = JSONFormatter()
    else:
        log_fmt = (
            "[%(asctime)s] [%(levelname)-8s] [%(name)s] "
            "[%(filename)s:%(lineno)d]: %(message)s"
        )
        date_fmt = "%Y-%m-%d %H:%M:%S"
        formatter = logging.Formatter(fmt=log_fmt, datefmt=date_fmt)

    # Console Handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional File Handler
    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_logger(name: str = "lake_ice_phenology") -> logging.Logger:
    """Retrieve an existing logger or create a default configured logger.

    Args:
        name: Name of the logger.

    Returns:
        Configured logging.Logger.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name=name)
    return logger
