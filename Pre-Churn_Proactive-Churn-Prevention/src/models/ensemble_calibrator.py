r"""IPCW-aware blending of survival curves with a one-parameter power calibration.

$$\hat S_{\text{ens}}(t\mid x)=\Big(\sum_m w_m \hat S_m(t\mid x)\Big)^{\gamma},\qquad w_m\propto \mathrm{IBS}_m^{-2},$$
where $\gamma>0$ is chosen on the validation set to minimise the IPCW integrated Brier score
(equivalent to rescaling the cumulative hazard $H\mapsto\gamma H$).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.metrics import integrated_brier_score

from src.evaluation.survival_metrics import safe_grid, to_surv
from src.models.base import BaseSurvivalModel


class EnsembleCalibrator(BaseSurvivalModel):
    name = "ensemble"

    def __init__(self, models: dict[str, BaseSurvivalModel], weights: dict[str, float] | None = None, gamma: float = 1.0):
        self.models = models
        w = weights or {k: 1.0 for k in models}
        s = sum(w.values())
        self.weights = {k: v / s for k, v in w.items()}
        self.gamma = gamma

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        """Fit blend weights (inverse-squared val IBS) and calibration exponent gamma on validation data."""
        grid = safe_grid(time, time_val)
        y_tr, y_va = to_surv(time, event), to_surv(time_val, event_val)

        def ibs(S):
            return float(integrated_brier_score(y_tr, y_va, np.minimum.accumulate(np.clip(S, 1e-6, 1 - 1e-6), axis=1), grid))

        scores = {k: ibs(m.predict_survival_function(X_val, grid)) for k, m in self.models.items()}
        inv = {k: 1.0 / v ** 2 for k, v in scores.items()}
        s = sum(inv.values())
        self.weights = {k: v / s for k, v in inv.items()}
        self.gamma = 1.0
        base = self._blend(X_val, grid)
        best_g, best = 1.0, ibs(base)
        for g in np.linspace(0.6, 1.6, 21):
            v = ibs(base ** g)
            if v < best:
                best_g, best = float(g), v
        self.gamma = best_g
        self.member_ibs = scores
        self.ibs_val = best
        return self

    def _blend(self, X, times) -> np.ndarray:
        return sum(self.weights[k] * m.predict_survival_function(X, times) for k, m in self.models.items())

    def predict_survival_function(self, X, times):
        return np.clip(self._blend(X, np.asarray(times, float)), 0, 1) ** self.gamma

    def predict_risk_score(self, X):
        g = np.arange(5.0, 181.0, 5.0)
        return -np.trapezoid(self.predict_survival_function(X, g), g, axis=1)

    def spec(self) -> dict:
        return {"weights": self.weights, "gamma": self.gamma}
