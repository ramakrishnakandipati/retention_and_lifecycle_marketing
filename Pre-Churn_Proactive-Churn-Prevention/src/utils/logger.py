"""Structured console + JSON-lines file logging into ``outputs/logs/``."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from src.utils.config import output_dir


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str = "churn", log_file: str = "pipeline.log") -> logging.Logger:
    """Return a logger writing human text to stderr and JSON lines to ``outputs/logs/<log_file>``."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    try:
        fh = logging.FileHandler(output_dir("logs") / log_file, encoding="utf-8")
        fh.setFormatter(_JsonFormatter())
        logger.addHandler(fh)
    except OSError:  # pragma: no cover - read-only FS
        pass
    return logger
