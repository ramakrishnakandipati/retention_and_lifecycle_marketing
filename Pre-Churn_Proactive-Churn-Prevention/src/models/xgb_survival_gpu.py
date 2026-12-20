r"""GPU XGBoost survival models.

* ``survival:cox``  - gradient-boosted log-risk $f_\theta(x)$ + Breslow baseline recovery.
* ``survival:aft``  - $\ln T_i=\mu+f_\theta(\mathbf x_i)+\sigma\epsilon_i$, so for normal errors
  $$\hat S(t\mid x)=1-\Phi\!\Big(\frac{\ln t-f_\theta(x)}{\sigma}\Big).$$
Both use ``tree_method='hist'`` and ``device='cuda'`` when available (CPU fallback is logged).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import logistic, norm

from src.models.base import BaseSurvivalModel, baseline_to_survival, breslow_baseline
from src.utils.gpu_utils import xgb_device
from src.utils.logger import get_logger

log = get_logger("xgb")


class XGBSurvivalGPU(BaseSurvivalModel):
    def __init__(self, objective: str = "cox", max_depth: int = 4, eta: float = 0.05, n_rounds: int = 400,
                 subsample: float = 0.8, colsample_bytree: float = 0.8, distribution: str = "normal",
                 scale: float = 1.0, prefer_cuda: bool = True, seed: int = 42):
        assert objective in ("cox", "aft")
        self.objective, self.name = objective, f"xgb_{objective}"
        self.params_ = dict(max_depth=max_depth, eta=eta, subsample=subsample, colsample_bytree=colsample_bytree)
        self.n_rounds, self.distribution, self.scale = n_rounds, distribution, scale
        self.device = xgb_device(prefer_cuda)
        self.seed = seed
        self.booster: xgb.Booster | None = None
        self.columns: list[str] = []
        self._ut = self._H0 = None
        self.best_iteration = None

    def _params(self) -> dict:
        p = dict(self.params_, tree_method="hist", device=self.device, seed=self.seed, verbosity=0)
        if self.objective == "cox":
            p.update(objective="survival:cox", eval_metric="cox-nloglik")
        else:
            p.update(objective="survival:aft", eval_metric="aft-nloglik", aft_loss_distribution=self.distribution,
                     aft_loss_distribution_scale=self.scale)
        return p

    def _dmatrix(self, X, time=None, event=None) -> xgb.DMatrix:
        arr = X[self.columns].to_numpy(np.float32)
        if time is None:
            return xgb.DMatrix(arr)
        t, e = np.asarray(time, float), np.asarray(event, int)
        if self.objective == "cox":
            return xgb.DMatrix(arr, label=np.where(e == 1, t, -t))
        d = xgb.DMatrix(arr)
        d.set_float_info("label_lower_bound", t)
        d.set_float_info("label_upper_bound", np.where(e == 1, t, np.inf))
        return d

    def fit(self, X, time, event, X_val=None, time_val=None, event_val=None):
        self.columns = list(X.columns)
        dtr = self._dmatrix(X, time, event)
        evals = [(dtr, "train")]
        if X_val is not None:
            evals.append((self._dmatrix(X_val, time_val, event_val), "val"))
        try:
            self.booster = xgb.train(self._params(), dtr, self.n_rounds, evals=evals,
                                     early_stopping_rounds=30 if X_val is not None else None, verbose_eval=False)
        except xgb.core.XGBoostError as exc:  # CUDA unavailable at runtime -> CPU fallback
            log.warning("XGBoost %s on %s failed (%s); falling back to CPU", self.objective, self.device, exc)
            self.device = "cpu"
            self.booster = xgb.train(self._params(), dtr, self.n_rounds, evals=evals,
                                     early_stopping_rounds=30 if X_val is not None else None, verbose_eval=False)
        self.best_iteration = getattr(self.booster, "best_iteration", None)
        log.info("xgb %s trained on %s (best_iter=%s)", self.objective, self.device, self.best_iteration)
        if self.objective == "cox":
            lp = self._margin(X)
            self._ut, self._H0 = breslow_baseline(time, event, lp)
        return self

    def _margin(self, X) -> np.ndarray:
        d = self._dmatrix(X)
        return self.booster.predict(d, output_margin=True, iteration_range=(0, (self.best_iteration or self.n_rounds - 1) + 1))

    def predict_survival_function(self, X, times):
        f = self._margin(X)
        t = np.asarray(times, float)
        if self.objective == "cox":
            return baseline_to_survival(self._ut, self._H0, f, t)
        z = (np.log(np.clip(t, 1e-6, None))[None, :] - f[:, None]) / self.scale
        return norm.sf(z) if self.distribution == "normal" else logistic.sf(z)

    def predict_risk_score(self, X):
        f = self._margin(X)
        return f if self.objective == "cox" else -f

    def feature_importance(self) -> pd.Series:
        g = self.booster.get_score(importance_type="gain")
        return pd.Series(g).reindex(self.columns).fillna(0.0).sort_values(ascending=False)

    def save(self, path: str) -> None:
        import joblib
        b = self.booster
        raw = bytes(b.save_raw("ubj"))
        self.booster = None
        try:
            joblib.dump({"obj": self, "raw": raw}, path)
        finally:
            self.booster = b

    @staticmethod
    def load(path: str, device: str | None = None) -> "XGBSurvivalGPU":
        """Load a saved model. Serving defaults to CPU inference (env CHURN_XGB_INFER_DEVICE=cuda to override)
        because CUDA boosters destroyed on foreign threads crashed the interpreter on Windows."""
        import os

        import joblib
        d = joblib.load(path)
        m: XGBSurvivalGPU = d["obj"]
        m.device = device or os.environ.get("CHURN_XGB_INFER_DEVICE", "cpu")
        m.booster = xgb.Booster()
        m.booster.load_model(bytearray(d["raw"]))
        m.booster.set_param({"device": m.device})
        return m
