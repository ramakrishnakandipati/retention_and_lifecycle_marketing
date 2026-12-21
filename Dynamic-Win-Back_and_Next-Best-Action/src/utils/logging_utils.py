"""Structured console + file logging into ``outputs/logs/``."""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
from typing import Any

from src.utils.output_manager import get_output_manager

_CONFIGURED: set[str] = set()
_LOCK = threading.Lock()


class _JsonFileFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(record.created))} | {record.levelname:<7} | {record.name} | {record.getMessage()}"


def get_logger(name: str = "nba") -> logging.Logger:
    """Logger writing to the console and ``outputs/logs/pipeline_execution.log``."""
    logger = logging.getLogger(name)
    with _LOCK:
        if name in _CONFIGURED:
            return logger
        logger.setLevel(logging.INFO)
        logger.propagate = False
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(sh)
        fh = logging.FileHandler(get_output_manager().path("logs", "pipeline_execution.log"), encoding="utf-8")
        fh.setFormatter(_JsonFileFormatter())
        logger.addHandler(fh)
        _CONFIGURED.add(name)
    return logger


def log_event(category: str, name: str, payload: dict[str, Any]) -> None:
    """Append a structured JSON line to a ``outputs/logs/*.jsonl`` file."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
    get_output_manager().append_jsonl(category, name, rec)


def tail_file(path: str, n: int = 50) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except FileNotFoundError:
        return ""


__all__ = ["get_logger", "log_event", "tail_file", "json"]
