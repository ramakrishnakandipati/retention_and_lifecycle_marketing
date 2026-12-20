r"""Classical survival models: L2-penalised Cox PH (lifelines) and Random Survival Forest (scikit-survival).

$$h(t\mid x)=h_0(t)\exp(\beta^\top x),\qquad
\ell(\beta)=\sum_{i:\delta_i=1}\Big[\beta^\top x_i-\ln\!\!\sum_{j\in\mathcal R(t_i)}\!e^{\beta^\top x_j}\Big]-\tfrac{\lambda}{2}\|\beta\|_2^2$$
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from src.models.base import BaseSurvivalModel, baseline_to_survival


class CoxPHModel(BaseSurvivalModel):
    name = "cox_ph"

    def __init__(self, penalizer: float = 0.05):
        self.penalizer = penalizer
        self.fitter: CoxPHFitter | None = None
        self.columns: list[str] = []
        self._ut = self._H0 = None

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        self.columns = list(X.columns)
        df = X.copy().astype(float)
        df["T"], df["E"] = np.asarray(time, float), np.asarray(event, int)
        self.fitter = CoxPHFitter(penalizer=self.penalizer, l1_ratio=0.0)
        self.fitter.fit(df, duration_col="T", event_col="E")
        bh = self.fitter.baseline_cumulative_hazard_.iloc[:, 0]
        self._ut, self._H0 = bh.index.to_numpy(float), bh.to_numpy(float)
        return self

    def _lp(self, X: pd.DataFrame) -> np.ndarray:
        beta = self.fitter.params_[self.columns].to_numpy(float)
        mu = self.fitter._norm_mean[self.columns].to_numpy(float)  # lifelines centres covariates internally
        return (X[self.columns].to_numpy(float) - mu) @ beta

    def predict_survival_function(self, X, times):
        return baseline_to_survival(self._ut, self._H0, self._lp(X), np.asarray(times, float))

    def predict_risk_score(self, X):
        return self._lp(X)

    def hazard_ratio_table(self) -> pd.DataFrame:
        """exp(beta_j) with 95% CI and p-values."""
        s = self.fitter.summary
        return pd.DataFrame({
            "feature": s.index, "hazard_ratio": s["exp(coef)"].to_numpy(),
            "hr_lower_95": s["exp(coef) lower 95%"].to_numpy(), "hr_upper_95": s["exp(coef) upper 95%"].to_numpy(),
            "p": s["p"].to_numpy()})


class RSFModel(BaseSurvivalModel):
    name = "rsf"

    def __init__(self, n_estimators: int = 100, min_samples_leaf: int = 50, max_samples: int = 8000, seed: int = 42):
        self.n_estimators, self.min_samples_leaf, self.max_samples, self.seed = n_estimators, min_samples_leaf, max_samples, seed
        self.rsf: RandomSurvivalForest | None = None
        self.columns: list[str] = []

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        self.columns = list(X.columns)
        n = len(X)
        idx = np.random.default_rng(self.seed).choice(n, size=min(n, self.max_samples), replace=False)
        y = Surv.from_arrays(np.asarray(event, bool)[idx], np.asarray(time, float)[idx])
        self.rsf = RandomSurvivalForest(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                        max_features="sqrt", n_jobs=-1, random_state=self.seed)
        self.rsf.fit(X.iloc[idx][self.columns].to_numpy(np.float32), y)
        return self

    def predict_survival_function(self, X, times):
        S = self.rsf.predict_survival_function(X[self.columns].to_numpy(np.float32), return_array=True)
        ut = self.rsf.unique_times_
        idx = np.searchsorted(ut, np.asarray(times, float), side="right") - 1
        out = np.where(idx[None, :] >= 0, S[:, np.clip(idx, 0, None)], 1.0)
        return out

    def predict_risk_score(self, X):
        return self.rsf.predict(X[self.columns].to_numpy(np.float32))
