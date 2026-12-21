"""GPU GBDT scorer (XGBoost `hist`/`cuda`, LightGBM fallback) + probability calibration.

$\\mathbf x_i=[\\mathbf x^{tab}_i\\parallel\\mathbf x^{friction}_i\\parallel\\mathbf z^{seq}_i]$,
margin $f(\\mathbf x_i)=\\sum_{m=1}^M\\eta\\,h_m(\\mathbf x_i)$, calibrated
$\\hat p_i=\\sigma(a f(\\mathbf x_i)+b)$ (Platt) or isotonic $g(f(\\mathbf x_i))$ fitted on a disjoint calibration cohort.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.utils.gpu_manager import xgb_device
from src.utils.logger import get_logger

log = get_logger("tab")


class HybridScorer:
    def __init__(self, cfg: dict, backend: str | None = None, calibration: str | None = None, seed: int = 42):
        self.cfg = cfg
        self.backend = backend or cfg.get("backend", "xgboost")
        self.calibration = calibration or cfg.get("calibration", "isotonic")
        self.seed = seed
        self.model = None
        self.calibrator = None
        self.features: list[str] = []
        self.n_iter = 0

    # ---- training ----
    def fit(self, X_tr: pd.DataFrame, y_tr, X_es: pd.DataFrame, y_es, X_cal: pd.DataFrame, y_cal) -> "HybridScorer":
        self.features = list(X_tr.columns)
        p = self.cfg["xgb"]
        if self.backend == "xgboost":
            self.model = xgb.XGBClassifier(
                tree_method="hist", device=xgb_device(), n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"], max_depth=p["max_depth"], subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"], min_child_weight=p["min_child_weight"],
                early_stopping_rounds=p["early_stopping_rounds"], eval_metric="logloss", random_state=self.seed)
            self.model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)], verbose=False)
            self.n_iter = int(self.model.best_iteration) + 1
            log.info(f"XGBoost trained on {xgb_device()} | best_iter={self.model.best_iteration}")
        else:
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(
                n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
                min_child_weight=p["min_child_weight"], random_state=self.seed, verbose=-1)
            self.model.fit(X_tr, y_tr, eval_set=[(X_es, y_es)],
                           callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)])
        m = self.margin(X_cal)
        if self.calibration == "platt":
            self.calibrator = LogisticRegression(C=1e6).fit(m[:, None], y_cal)
        else:
            self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(m, y_cal)
        return self

    # ---- inference ----
    def margin(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        if self.backend == "xgboost":
            return self.model.get_booster().predict(xgb.DMatrix(X), output_margin=True,
                                                    iteration_range=(0, self.n_iter))
        return self.model.predict(X, raw_score=True)

    def predict_raw(self, X: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.margin(X)))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        m = self.margin(X)
        if self.calibration == "platt":
            return self.calibrator.predict_proba(m[:, None])[:, 1]
        return np.clip(self.calibrator.predict(m), 0.0, 1.0)

    def contribs(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        """TreeSHAP in margin (log-odds) space: phi (N,D) with f(x)=phi0+sum_j phi_j."""
        X = X[self.features]
        if self.backend == "xgboost":
            c = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True,
                                                 iteration_range=(0, self.n_iter))
        else:
            c = self.model.predict(X, pred_contrib=True)
        return c[:, :-1], float(c[:, -1].mean())

    # ---- persistence ----
    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        if self.backend == "xgboost":
            self.model.get_booster().save_model(d / "xgb_scorer.json")
            bi = int(self.model.best_iteration)
        else:
            joblib.dump(self.model, d / "lgbm_scorer.joblib")
            bi = -1
        joblib.dump(self.calibrator, d / "calibrator.joblib")
        (d / "scorer_meta.json").write_text(json.dumps({
            "backend": self.backend, "calibration": self.calibration, "features": self.features, "best_iteration": bi}))

    @classmethod
    def load(cls, d: Path) -> "HybridScorer":
        meta = json.loads((d / "scorer_meta.json").read_text())
        s = cls({}, meta["backend"], meta["calibration"])
        s.features = meta["features"]
        s.calibrator = joblib.load(d / "calibrator.joblib")
        if s.backend == "xgboost":
            clf = xgb.XGBClassifier()
            clf.load_model(d / "xgb_scorer.json")
            clf.get_booster().set_param({"device": xgb_device()})
            s.n_iter = meta["best_iteration"] + 1
            s.model = clf
        else:
            s.model = joblib.load(d / "lgbm_scorer.joblib")
        return s
