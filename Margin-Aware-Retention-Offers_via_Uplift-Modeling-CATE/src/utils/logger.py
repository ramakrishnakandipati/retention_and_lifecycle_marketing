"""Structured logging: human console + JSON-lines file in outputs/logs/."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from src.utils.config import output_dir


class ConsoleFormatter(logging.Formatter):
    def format(self, record):
        base = super().format(record)
        ctx = getattr(record, "ctx", None)
        return f"{base} {json.dumps(ctx, default=str)}" if ctx else base


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        ctx = getattr(record, "ctx", None)
        if ctx:
            payload.update(ctx)
        return json.dumps(payload, default=str)


def get_logger(name: str = "retention") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(ConsoleFormatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    try:
        fh = logging.FileHandler(output_dir("logs") / "pipeline.jsonl", encoding="utf-8")
        fh.setFormatter(JsonFormatter())
        logger.addHandler(fh)
    except OSError:  # pragma: no cover
        pass
    return logger
