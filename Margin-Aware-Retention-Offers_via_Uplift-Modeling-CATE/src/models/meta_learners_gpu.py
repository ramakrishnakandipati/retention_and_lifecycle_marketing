r"""GPU (XGBoost ``device='cuda'``) causal meta-learners + EconML CausalForestDML.

All learners estimate the *renewal* CATE $\tau_R(x)$ (binary outcome) and expose

    fit(X, y, t) -> self
    predict(X, alpha) -> {"tau", "tau_lo", "tau_hi", "tau_std"}

* **X-Learner** (Kunzel et al.): mu0/mu1 -> imputed effects -> tau0/tau1, blended by e(x).
* **DR-Learner** (Kennedy): cross-fitted doubly-robust pseudo-outcome regressed on X.
* **CausalForestDML** (Athey/Wager/Chernozhukov): Robinson-residualised honest forest
  with XGBoost nuisance models; 95% asymptotic CIs from ``effect_interval``.

Meta-learner intervals come from a bootstrap of the *whole* learner
(``meta_bootstrap`` refits), a standard but approximate uncertainty estimate.
Propensities are clipped to [0.05, 0.95] (positivity).
"""
from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm
from sklearn.model_selection import KFold
from xgboost import XGBClassifier, XGBRegressor

from src.utils.gpu_utils import xgb_params


def _clf(cfg, seed=0):
    return XGBClassifier(**xgb_params(random_state=seed, **cfg))


def _reg(cfg, seed=0):
    return XGBRegressor(**xgb_params(random_state=seed, **cfg))


def _proba(m, X):
    return m.predict_proba(X)[:, 1]


class _BootstrapUncertainty:
    """Mixin: `_fit_point` fits one learner; `fit` bootstraps for uncertainty."""

    def _fit_point(self, X, y, t, seed):  # pragma: no cover - abstract
        raise NotImplementedError

    def _predict_point(self, state, X):  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X, y, t):
        t0 = time.time()
        self.state = self._fit_point(X, y, t, 0)
        self.boot_states = []
        rng = np.random.default_rng(self.seed)
        for b in range(self.n_boot):
            idx = rng.integers(0, len(X), len(X))
            self.boot_states.append(self._fit_point(X[idx], y[idx], t[idx], b + 1))
        self.train_seconds = time.time() - t0
        return self

    def predict(self, X, alpha=0.05):
        tau = self._predict_point(self.state, X)
        if self.boot_states:
            B = np.stack([self._predict_point(s, X) for s in self.boot_states])
            std = B.std(0, ddof=1)
        else:
            std = np.zeros_like(tau)
        z = float(norm.ppf(1 - alpha))
        return {"tau": tau, "tau_lo": tau - z * std, "tau_hi": tau + z * std, "tau_std": std}


class XLearnerGPU(_BootstrapUncertainty):
    name = "X-Learner (XGB-CUDA)"

    def __init__(self, xgb_cfg: dict, n_boot: int = 8, clip=(0.05, 0.95), seed: int = 42):
        self.cfg, self.n_boot, self.clip, self.seed = dict(xgb_cfg), n_boot, clip, seed
        self.boot_states, self.train_seconds = [], 0.0

    def _fit_point(self, X, y, t, seed):
        c = self.cfg
        m0 = _clf(c, seed).fit(X[t == 0], y[t == 0])
        m1 = _clf(c, seed).fit(X[t == 1], y[t == 1])
        d1 = y[t == 1] - _proba(m0, X[t == 1])          # treated: observed - imputed control
        d0 = _proba(m1, X[t == 0]) - y[t == 0]          # control: imputed treated - observed
        tau1 = _reg(c, seed).fit(X[t == 1], d1)
        tau0 = _reg(c, seed).fit(X[t == 0], d0)
        ps = _clf(c, seed).fit(X, t)
        return dict(tau0=tau0, tau1=tau1, ps=ps, m0=m0)

    def _predict_point(self, s, X):
        e = np.clip(_proba(s["ps"], X), *self.clip)
        return e * s["tau0"].predict(X) + (1 - e) * s["tau1"].predict(X)


class DRLearnerGPU(_BootstrapUncertainty):
    name = "DR-Learner (XGB-CUDA)"

    def __init__(self, xgb_cfg: dict, n_boot: int = 8, clip=(0.05, 0.95), seed: int = 42, n_folds: int = 3):
        self.cfg, self.n_boot, self.clip, self.seed, self.k = dict(xgb_cfg), n_boot, clip, seed, n_folds
        self.boot_states, self.train_seconds = [], 0.0

    def _fit_point(self, X, y, t, seed):
        c = self.cfg
        psi = np.zeros(len(X))
        for tr, te in KFold(self.k, shuffle=True, random_state=seed).split(X):
            m0 = _clf(c, seed).fit(X[tr][t[tr] == 0], y[tr][t[tr] == 0])
            m1 = _clf(c, seed).fit(X[tr][t[tr] == 1], y[tr][t[tr] == 1])
            ps = _clf(c, seed).fit(X[tr], t[tr])
            e = np.clip(_proba(ps, X[te]), *self.clip)
            mu0, mu1 = _proba(m0, X[te]), _proba(m1, X[te])
            mu_t = np.where(t[te] == 1, mu1, mu0)
            psi[te] = mu1 - mu0 + (t[te] - e) / (e * (1 - e)) * (y[te] - mu_t)
        return dict(final=_reg(c, seed).fit(X, psi))

    def _predict_point(self, s, X):
        return s["final"].predict(X)


class CausalForestDMLGPU:
    """EconML CausalForestDML with XGBoost-CUDA nuisance models."""

    name = "CausalForestDML (XGB-CUDA)"

    def __init__(self, xgb_cfg: dict, cf_cfg: dict, clip=(0.05, 0.95), seed: int = 42):
        self.xgb_cfg, self.cf_cfg, self.clip, self.seed = dict(xgb_cfg), dict(cf_cfg), clip, seed
        self.train_seconds = 0.0

    def fit(self, X, y, t):
        from econml.dml import CausalForestDML
        t0 = time.time()
        c = self.cf_cfg
        self.model = CausalForestDML(
            model_y=_reg(self.xgb_cfg, self.seed), model_t=_clf(self.xgb_cfg, self.seed),
            discrete_treatment=True, cv=c["cv"], n_estimators=max(4, (int(c["n_estimators"]) // 4) * 4),   # econml: divisible by subforest_size=4
            
            min_samples_leaf=c["min_samples_leaf"], max_depth=c["max_depth"], max_samples=c["max_samples"],
            random_state=self.seed, n_jobs=-1,
        )
        self.model.fit(y, t, X=X)
        self.train_seconds = time.time() - t0
        return self

    def predict(self, X, alpha=0.05):
        tau = np.asarray(self.model.effect(X)).ravel()
        lo, hi = self.model.effect_interval(X, alpha=alpha)
        lo, hi = np.asarray(lo).ravel(), np.asarray(hi).ravel()
        z = float(norm.ppf(1 - alpha / 2))
        return {"tau": tau, "tau_lo": lo, "tau_hi": hi, "tau_std": (hi - lo) / (2 * z)}
