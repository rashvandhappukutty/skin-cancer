"""Structured logging helpers used by every module."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from core.config import settings

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter for traceable research runs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str | None = None, json_logs: bool | None = None) -> None:
    """Configure the root SKIN-FUSE logger once."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = (level or settings.log_level or "INFO").upper()
    json_logs = settings.log_json if json_logs is None else json_logs
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("skinfuse")
    logger.setLevel(getattr(logging, level, logging.INFO))
    logger.propagate = False
    formatter: logging.Formatter
    if json_logs:
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    try:
        file_handler = logging.FileHandler(
            settings.log_dir / "skinfuse.log", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        pass
    _CONFIGURED = True


def get_logger(name: str = "skinfuse") -> logging.Logger:
    """Return a namespaced logger under the ``skinfuse`` root."""
    configure_logging()
    if name == "skinfuse" or name.startswith("skinfuse."):
        return logging.getLogger(name)
    return logging.getLogger(f"skinfuse.{name}")
