"""Config + path helpers shared by every module."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def output_dir(*sub: str) -> Path:
    base = Path(os.getenv("OUTPUT_DIR", "outputs"))
    if not base.is_absolute():
        base = ROOT / base
    d = base.joinpath(*sub)
    d.mkdir(parents=True, exist_ok=True)
    return d
