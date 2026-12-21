"""Config + path helpers.

Windows: $\\mathcal{W}_{obs}=[T_0,T_0+\\Delta t]$, $\\mathcal{W}_{target}=(T_0+\\Delta t,T_0+60d]$ are set in configs/config.yaml.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
MODELS = OUT / "models"
METRICS = OUT / "metrics"
PLOTS = OUT / "plots"
LOGS = OUT / "logs"

load_dotenv(ROOT / ".env")


def ensure_dirs() -> None:
    for d in (MODELS, METRICS, PLOTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> dict:
    with open(path or ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
