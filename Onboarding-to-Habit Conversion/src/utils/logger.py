"""Structured JSON file logging + readable console logging."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from src.utils.config import LOGS, ensure_dirs


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            d.update(extra)
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


def get_logger(name: str, logfile: str = "pipeline_execution.log") -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    ensure_dirs()
    log.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))
    fh = logging.FileHandler(LOGS / logfile, encoding="utf-8")
    fh.setFormatter(_JsonFormatter())
    log.addHandler(ch)
    log.addHandler(fh)
    log.propagate = False
    return log
