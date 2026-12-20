"""Configuration + output-path helpers.

All artifacts live under ``outputs/`` (override with env ``CHURN_OUTPUT_DIR``).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBDIRS = ("data", "models", "plots", "feature_visualizations", "metrics", "screenshots", "logs")


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Load ``config/config.yaml`` (cached)."""
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(p, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def output_dir(sub: str | None = None) -> Path:
    """Return (and create) the outputs directory or one of its subdirectories."""
    base = Path(os.environ.get("CHURN_OUTPUT_DIR", ROOT / "outputs"))
    for s in SUBDIRS:
        (base / s).mkdir(parents=True, exist_ok=True)
    return base / sub if sub else base
