r"""Unified survival-model interface and shared Breslow baseline estimator.

Breslow cumulative baseline hazard for linear predictor $f_j$:
$$\hat H_0(t)=\sum_{i:\,t_i\le t,\ \delta_i=1}\frac{1}{\sum_{j\in\mathcal R(t_i)}\exp(f_j)},\qquad
\hat S(t\mid x)=\exp\!\big(-\hat H_0(t)\,e^{f(x)}\big).$$
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

GRID = np.arange(1.0, 366.0)  # dense daily grid used for hazards / integrals


def breslow_baseline(time: np.ndarray, event: np.ndarray, lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique event times, cumulative baseline hazard H0 at those times)."""
    order = np.argsort(time, kind="stable")
    t, e = np.asarray(time)[order], np.asarray(event)[order]
    w = np.exp(np.clip(np.asarray(lp, float)[order], -30, 30))
    risk = np.cumsum(w[::-1])[::-1]  # sum of exp(f_j) over j with T_j >= t_i (ties handled below)
    ut, first = np.unique(t, return_index=True)
    risk_at = risk[first]
    d = np.array([e[t == u].sum() for u in ut]) if len(ut) < 5000 else np.add.reduceat(e, first)
    return ut, np.cumsum(d / risk_at)


def baseline_to_survival(ut: np.ndarray, H0: np.ndarray, lp: np.ndarray, times: np.ndarray) -> np.ndarray:
    """S(t|x) = exp(-H0(t) exp(lp)) with step interpolation of H0 on ``times``."""
    idx = np.searchsorted(ut, times, side="right") - 1
    h0 = np.where(idx >= 0, H0[np.clip(idx, 0, None)], 0.0)
    return np.exp(-h0[None, :] * np.exp(np.clip(lp, -30, 30))[:, None])


class BaseSurvivalModel(ABC):
    """fit / predict_survival_function / predict_hazard / predict_risk_score."""

    name: str = "base"
    version: str = "1.0"

    @abstractmethod
    def fit(self, X: pd.DataFrame, time: np.ndarray, event: np.ndarray,
            X_val: pd.DataFrame | None = None, time_val: np.ndarray | None = None,
            event_val: np.ndarray | None = None) -> "BaseSurvivalModel": ...

    @abstractmethod
    def predict_survival_function(self, X: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Return (n, len(times)) survival probabilities."""

    @abstractmethod
    def predict_risk_score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = higher risk of churning sooner."""

    def predict_hazard(self, X: pd.DataFrame, times: np.ndarray, width: float = 7.0) -> np.ndarray:
        r"""Smoothed $\hat h(t)=-\Delta\ln S/\Delta t$ over a ``width``-day window centred on each t."""
        t = np.asarray(times, float)
        lo, hi = np.clip(t - width / 2, 0.0, None), t + width / 2
        S = self.predict_survival_function(X, np.concatenate([lo, hi]))
        n = len(t)
        S_lo = np.clip(np.where(lo[None, :] <= 0, 1.0, S[:, :n]), 1e-9, 1)
        S_hi = np.clip(S[:, n:], 1e-9, 1)
        return np.maximum(np.log(S_lo) - np.log(S_hi), 0.0) / (hi - lo)[None, :]

    def hazard_slope(self, X: pd.DataFrame, t: float, width: float = 7.0) -> np.ndarray:
        r"""$\partial \hat h/\partial t$ at day ``t`` via central difference of smoothed hazards."""
        h = self.predict_hazard(X, np.array([t - width, t + width]), width=width)
        return (h[:, 1] - h[:, 0]) / (2 * width)

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "BaseSurvivalModel":
        import joblib
        return joblib.load(path)

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version}
