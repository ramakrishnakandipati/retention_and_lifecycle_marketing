"""Centralised ``outputs/`` manager: creates the artifact tree, tracks and indexes every artifact.

Every module writes through :class:`OutputManager` so that ``outputs/manifest.json`` is an
always-current registry (path, category, size, sha-less mtime, description).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from src.utils.config import ROOT

CATEGORIES: tuple[str, ...] = ("models", "plots", "feature_visualizations", "screenshots", "metrics", "logs")

EXPECTED_ARTIFACTS: dict[str, list[str]] = {
    "models": ["linear_thompson_gpu.pt", "neural_thompson_gpu.pt", "offline_cql_gpu.pt",
               "xgb_reward_nuisance.json", "xgb_propensity_model.json", "feature_preprocessor.joblib"],
    "plots": ["cumulative_regret_curves.png", "neural_ts_training_loss.png", "cql_bellman_conservative_loss.png",
              "ope_policy_comparison_ci.png", "uplift_vs_optout_pareto.png", "calibration_reliability.png"],
    "feature_visualizations": ["dormancy_seasonality_dist.png", "channel_fatigue_decay.png",
                               "arm_selection_heatmap.png", "guardrail_masking_funnel.png",
                               "feature_importance_shap.png"],
    "screenshots": ["api_swagger_docs.png", "streamlit_tab1_decision.png", "streamlit_tab2_cql_journey.png",
                    "streamlit_tab3_ope_eval.png", "streamlit_tab4_telemetry.png", "streamlit_tab5_math_docs.png", "streamlit_tab6_end_to_end_flow.png"],
    "metrics": ["training_history.jsonl", "ope_evaluation_summary.json", "policy_kpi_comparison.csv",
                "guardrail_audit_stats.json", "inference_latency_bench.json", "training_summary.json",
                "end_to_end_flow.json"],
    "logs": ["pipeline_execution.log", "api_requests.jsonl", "llm_generation.jsonl"],
}


class OutputManager:
    """Initialises and indexes the ``outputs/`` hierarchy."""

    _lock = threading.Lock()

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or os.getenv("NBA_OUTPUTS_DIR") or ROOT / "outputs").resolve()
        self.cache_dir = ROOT / "data" / "cache"
        self.ensure_tree()

    def ensure_tree(self) -> None:
        """Create every category folder with a ``.gitkeep`` placeholder."""
        for cat in CATEGORIES:
            d = self.root / cat
            d.mkdir(parents=True, exist_ok=True)
            keep = d / ".gitkeep"
            if not keep.exists():
                keep.touch()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path(self, category: str, name: str) -> Path:
        """Absolute path of an artifact inside a category."""
        if category not in CATEGORIES:
            raise KeyError(f"unknown output category {category!r}")
        return self.root / category / name

    def register(self, category: str, name: str, description: str = "") -> Path:
        """Record an artifact in ``manifest.json`` (call after writing it)."""
        p = self.path(category, name)
        with self._lock:
            manifest = self._read_manifest()
            manifest["artifacts"][f"{category}/{name}"] = {
                "category": category,
                "name": name,
                "size_bytes": p.stat().st_size if p.exists() else 0,
                "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)) if p.exists() else None,
                "description": description,
            }
            manifest["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return p

    def _read_manifest(self) -> dict[str, Any]:
        mp = self.root / "manifest.json"
        if mp.exists():
            try:
                return json.loads(mp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"artifacts": {}, "updated": None}

    def write_json(self, category: str, name: str, obj: Any, description: str = "") -> Path:
        p = self.path(category, name)
        p.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
        return self.register(category, name, description)

    def append_jsonl(self, category: str, name: str, obj: Any) -> None:
        p = self.path(category, name)
        with self._lock, open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, default=_json_default) + "\n")

    def list_artifacts(self) -> dict[str, list[str]]:
        """Actual files present per category (excluding ``.gitkeep``)."""
        return {c: sorted(f.name for f in (self.root / c).iterdir() if f.is_file() and f.name != ".gitkeep")
                for c in CATEGORIES}

    def audit(self) -> dict[str, dict[str, Any]]:
        """Compare disk contents with the mandated hierarchy."""
        out: dict[str, dict[str, Any]] = {}
        present = self.list_artifacts()
        for cat, names in EXPECTED_ARTIFACTS.items():
            missing = [n for n in names if n not in present[cat]]
            empty = [n for n in names if n in present[cat] and self.path(cat, n).stat().st_size == 0]
            out[cat] = {"expected": len(names), "missing": missing, "empty": empty}
        return out


def _json_default(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


_OM: OutputManager | None = None


def get_output_manager() -> OutputManager:
    """Process-wide singleton."""
    global _OM
    if _OM is None:
        _OM = OutputManager()
    return _OM
