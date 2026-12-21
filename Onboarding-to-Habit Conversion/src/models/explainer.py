"""TreeSHAP driver extraction and the Friction Impact Index.

$$f(\\mathbf x_i)=\\phi_0+\\sum_{j=1}^D\\phi_{i,j},\\qquad
\\Phi_i^{friction}=\\sum_{j\\in\\mathcal F_{friction}}\\max(0,-\\phi_{i,j})$$

Attributions are in log-odds (margin) space; feature groups come from `FEATURE_META`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.tabular_features import FEATURE_META
from src.models.tabular_scorer import HybridScorer


class Explainer:
    def __init__(self, scorer: HybridScorer):
        self.scorer = scorer
        self.cols = scorer.features
        self.group = np.array([FEATURE_META.get(c, ("neutral", c))[0] for c in self.cols])
        self.label = [FEATURE_META.get(c, ("neutral", c))[1] for c in self.cols]
        self.fr_mask = self.group == "friction"
        self.af_mask = self.group == "affinity"

    def shap(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        return self.scorer.contribs(X)

    def friction_index(self, phi: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, -phi[:, self.fr_mask]).sum(1)

    def affinity_index(self, phi: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, phi[:, self.af_mask]).sum(1)

    def drivers(self, X: pd.DataFrame, phi: np.ndarray, i: int, top_k: int = 3) -> dict:
        """Top positive (affinity/lift) and negative (friction/drag) drivers for row i."""
        row, v = phi[i], X[self.cols].iloc[i].values
        order = np.argsort(row)
        mk = lambda j: {"feature": self.cols[j], "label": self.label[j], "group": str(self.group[j]),
                        "value": None if pd.isna(v[j]) else float(v[j]), "phi": float(row[j])}
        neg = [mk(j) for j in order[:top_k] if row[j] < 0]
        pos = [mk(j) for j in order[::-1][:top_k] if row[j] > 0]
        return {"positive": pos, "negative": neg}

    def global_importance(self, phi: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame({"feature": self.cols, "label": self.label, "group": self.group,
                           "mean_abs_phi": np.abs(phi).mean(0)})
        return df.sort_values("mean_abs_phi", ascending=False).reset_index(drop=True)
