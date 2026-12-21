"""Configuration loader: YAML + .env overrides."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Load configs/config.yaml and apply environment overrides for the LLM."""
    with open(ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    llm = cfg["llm"]
    llm["base_url"] = os.getenv("OPENAI_BASE_URL", llm["base_url"])
    llm["model"] = os.getenv("LLM_MODEL", llm["model"])
    llm["timeout_s"] = float(os.getenv("LLM_TIMEOUT_S", llm["timeout_s"]))
    return cfg
