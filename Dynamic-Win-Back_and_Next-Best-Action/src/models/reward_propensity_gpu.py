r"""GPU XGBoost nuisance estimators for Doubly-Robust OPE (``device="cuda"``, ``tree_method="hist"``).

* $\hat\mu(\mathbf x,a)$: direct reward model on $[\mathbf x;\mathbf z_a]$
* $\hat\pi_0(a\mid\mathbf x)$: multiclass logging-propensity model, renormalised over the allowed set
* auxiliary conversion / opt-out classifiers (calibration and SHAP attribution)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xgboost as xgb

from src.data.feature_engineering import xz_all, xz_arms
from src.utils.gpu_utils import xgb_device

warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")


def _common() -> dict[str, Any]:
    return {"tree_method": "hist", "device": xgb_device(), "n_jobs": 4, "verbosity": 0}


class XGBNuisance:
    def __init__(self, cfg: dict[str, Any], n_arms: int) -> None:
        self.cfg, self.A = cfg, n_arms
        self.reward: xgb.XGBRegressor | None = None
        self.propensity: xgb.XGBClassifier | None = None
        self.conversion: xgb.XGBClassifier | None = None
        self.optout: xgb.XGBClassifier | None = None
        self.classes: np.ndarray = np.arange(n_arms)

    def fit(self, x: torch.Tensor, arm: torch.Tensor, reward: torch.Tensor, conv: torch.Tensor, opt: torch.Tensor,
            logger: Any | None = None) -> None:
        xz = xz_arms(x, arm).cpu().numpy()
        xn, an = x.cpu().numpy(), arm.cpu().numpy()
        self.reward = xgb.XGBRegressor(**self.cfg["reward"], **_common()).fit(xz, reward.cpu().numpy())
        if logger: logger.info("xgb reward nuisance trained")
        touch = an != 0
        self.conversion = xgb.XGBClassifier(**self.cfg["optout"], **_common()).fit(xz, conv.cpu().numpy().astype(int))
        self.optout = xgb.XGBClassifier(**self.cfg["optout"], **_common()).fit(xz[touch], opt.cpu().numpy()[touch].astype(int))
        pc = self.cfg["propensity"]
        n = min(int(pc["max_rows"]), xn.shape[0])
        sel = np.random.default_rng(0).choice(xn.shape[0], n, replace=False)
        params = {k: v for k, v in pc.items() if k != "max_rows"}
        classes, y_idx = np.unique(an[sel], return_inverse=True)       # arms never logged are dropped, then re-expanded
        self.classes = classes
        self.propensity = xgb.XGBClassifier(**params, objective="multi:softprob", **_common()).fit(xn[sel], y_idx)
        self.propensity.get_booster().set_attr(classes=json.dumps([int(c) for c in classes]))
        if logger: logger.info("xgb propensity model trained")

    # ------------------------------------------------------------------ inference
    def mu_all(self, x: torch.Tensor, chunk: int = 4000) -> torch.Tensor:
        """$\\hat\\mu(\\mathbf x,a)$ for every arm, ``[B, A]`` on ``x.device``."""
        out = []
        for i in range(0, x.shape[0], chunk):
            z = xz_all(x[i:i + chunk])
            p = self.reward.predict(z.reshape(-1, z.shape[-1]).cpu().numpy())
            out.append(torch.as_tensor(p, device=x.device).reshape(z.shape[0], self.A))
        return torch.cat(out).float()

    def mu_arm(self, x: torch.Tensor, arm: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.reward.predict(xz_arms(x, arm).cpu().numpy()), device=x.device).float()

    def propensity_arm(self, x: torch.Tensor, allowed: torch.Tensor, arm: torch.Tensor) -> torch.Tensor:
        """$\\hat\\pi_0(a_i\\mid\\mathbf x_i)$ renormalised over $\\mathcal A_t$."""
        raw = torch.as_tensor(self.propensity.predict_proba(x.cpu().numpy()), device=x.device).float()
        full = torch.zeros(x.shape[0], self.A, device=x.device)
        full[:, torch.as_tensor(self.classes, device=x.device)] = raw
        p = full * allowed.float()
        p = p / p.sum(1, keepdim=True).clamp(min=1e-9)
        return p.gather(1, arm.unsqueeze(1)).squeeze(1)

    def prob_conversion(self, x: torch.Tensor, arm: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(self.conversion.predict_proba(xz_arms(x, arm).cpu().numpy())[:, 1], device=x.device).float()

    # ------------------------------------------------------------------ persistence
    def save(self, models_dir: Path) -> None:
        self.reward.save_model(models_dir / "xgb_reward_nuisance.json")
        self.propensity.save_model(models_dir / "xgb_propensity_model.json")
        self.conversion.save_model(models_dir / "xgb_conversion_model.json")
        self.optout.save_model(models_dir / "xgb_optout_model.json")

    @classmethod
    def load(cls, cfg: dict[str, Any], n_arms: int, models_dir: Path) -> "XGBNuisance":
        m = cls(cfg, n_arms)
        m.reward = xgb.XGBRegressor(**_common()); m.reward.load_model(models_dir / "xgb_reward_nuisance.json")
        m.propensity = xgb.XGBClassifier(**_common()); m.propensity.load_model(models_dir / "xgb_propensity_model.json")
        m.classes = np.asarray(json.loads(m.propensity.get_booster().attr("classes")))
        m.conversion = xgb.XGBClassifier(**_common()); m.conversion.load_model(models_dir / "xgb_conversion_model.json")
        m.optout = xgb.XGBClassifier(**_common()); m.optout.load_model(models_dir / "xgb_optout_model.json")
        return m
