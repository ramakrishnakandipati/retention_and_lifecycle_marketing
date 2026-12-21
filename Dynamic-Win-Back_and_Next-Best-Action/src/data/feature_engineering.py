r"""Context features and the factored joint representation.

$$\phi(\mathbf{x}_t, a) = \big[\mathbf{x}_t \,;\, \mathbf{z}_a \,;\, \text{vec}(\mathbf{x}_t \otimes \mathbf{z}_{\text{channel}(a)})\big] \in \mathbb{R}^d$$

Engineered signals: recency decay $e^{-(d-270)/200}$, seasonal-window closeness $e^{-|s|/30}$,
rolling 7-day touch counter, unopened streak, price elasticity and cyclical local hour.
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import torch

from src.data.action_space import ActionRegistry, get_registry

CTX_COLS: list[str] = [
    "days_dormant", "historical_ltv", "gross_margin_rate", "touches_last_7d", "unopened_streak",
    "sms_opt_in", "push_opt_in", "email_opt_in", "local_hour", "seasonality_delta_days",
    "preferred_channel", "order_value", "price_elasticity", "day_idx",
]
CI: dict[str, int] = {c: i for i, c in enumerate(CTX_COLS)}
N_CTX = len(CTX_COLS)
X_NAMES: list[str] = [
    "dormant_norm", "log_ltv", "gross_margin", "touches_7d", "unopened_streak", "sms_opt_in", "push_opt_in",
    "email_opt_in", "hour_sin", "hour_cos", "season_delta", "season_close", "recency_decay", "price_elasticity",
    "pref_email", "pref_sms", "pref_push", "bias", "log_order_value",
]
NX = len(X_NAMES)
MIN_DORMANT = 270.0


def build_x(ctx: torch.Tensor) -> torch.Tensor:
    """Raw context ``[B, N_CTX]`` -> engineered features ``[B, NX]``."""
    c = ctx
    d = c[:, CI["days_dormant"]]
    s = c[:, CI["seasonality_delta_days"]]
    h = c[:, CI["local_hour"]]
    pref = c[:, CI["preferred_channel"]].long().clamp(0, 2)
    ang = 2 * torch.pi * h / 24.0
    cols = [
        ((d - MIN_DORMANT) / 450.0).clamp(0, 2),
        torch.log1p(c[:, CI["historical_ltv"]]) / 8.0,
        c[:, CI["gross_margin_rate"]],
        c[:, CI["touches_last_7d"]] / 4.0,
        c[:, CI["unopened_streak"]] / 6.0,
        c[:, CI["sms_opt_in"]], c[:, CI["push_opt_in"]], c[:, CI["email_opt_in"]],
        torch.sin(ang), torch.cos(ang),
        (s / 90.0).clamp(-2, 2),
        torch.exp(-s.abs() / 30.0),
        torch.exp(-(d - MIN_DORMANT).clamp(min=0) / 200.0),
        c[:, CI["price_elasticity"]],
        (pref == 0).float(), (pref == 1).float(), (pref == 2).float(),
        torch.ones_like(d),
        torch.log1p(c[:, CI["order_value"]]) / 6.0,
    ]
    return torch.stack(cols, dim=1).float()


def phi_dim(reg: ActionRegistry | None = None) -> int:
    reg = reg or get_registry()
    return NX + reg.z_dim + NX * len(reg.channels)


def phi_arms(x: torch.Tensor, arm_idx: torch.Tensor, reg: ActionRegistry | None = None) -> torch.Tensor:
    """phi for one chosen arm per row: ``x [B,NX]``, ``arm_idx [B]`` -> ``[B,d]``."""
    reg = reg or get_registry()
    t = reg.tensors(x.device)
    z = t["z"][arm_idx]
    zc = t["z_channel"][arm_idx]
    inter = (x.unsqueeze(2) * zc.unsqueeze(1)).reshape(x.shape[0], -1)
    return torch.cat([x, z, inter], dim=1)


def phi_all(x: torch.Tensor, reg: ActionRegistry | None = None) -> torch.Tensor:
    """phi for every arm: ``x [B,NX]`` -> ``[B,A,d]``."""
    reg = reg or get_registry()
    t = reg.tensors(x.device)
    B, A = x.shape[0], reg.n_arms
    xe = x.unsqueeze(1).expand(B, A, NX)
    ze = t["z"].unsqueeze(0).expand(B, A, reg.z_dim)
    inter = (x.unsqueeze(1).unsqueeze(3) * t["z_channel"].unsqueeze(0).unsqueeze(2)).reshape(B, A, -1)
    return torch.cat([xe, ze, inter], dim=2)


def xz_all(x: torch.Tensor, reg: ActionRegistry | None = None) -> torch.Tensor:
    """Input ``[x ; z_a]`` for every arm (neural backbone / XGBoost): ``[B,A,NX+z]``."""
    reg = reg or get_registry()
    t = reg.tensors(x.device)
    B, A = x.shape[0], reg.n_arms
    return torch.cat([x.unsqueeze(1).expand(B, A, NX), t["z"].unsqueeze(0).expand(B, A, reg.z_dim)], dim=2)


def xz_arms(x: torch.Tensor, arm_idx: torch.Tensor, reg: ActionRegistry | None = None) -> torch.Tensor:
    reg = reg or get_registry()
    return torch.cat([x, reg.tensors(x.device)["z"][arm_idx]], dim=1)


def state_features(ctx: torch.Tensor, horizon: int) -> torch.Tensor:
    """CQL state = engineered x plus normalised day index."""
    x = build_x(ctx)
    return torch.cat([x, (ctx[:, CI["day_idx"]] / float(horizon)).unsqueeze(1)], dim=1)


class FeaturePreprocessor:
    """Fitted scalers + registry metadata (persisted as ``feature_preprocessor.joblib``)."""

    def __init__(self) -> None:
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.reward_scale: float = 1.0
        self.ctx_cols = CTX_COLS
        self.x_names = X_NAMES
        self.registry_meta: dict[str, Any] = {}

    def fit(self, x: torch.Tensor, rewards: torch.Tensor, reg: ActionRegistry | None = None) -> "FeaturePreprocessor":
        mean = x.mean(0).cpu().numpy(); std = x.std(0).cpu().numpy()
        std[std < 1e-6] = 1.0
        mean[X_NAMES.index("bias")] = 0.0; std[X_NAMES.index("bias")] = 1.0
        self.x_mean, self.x_std = mean.astype(np.float32), std.astype(np.float32)
        self.reward_scale = float(rewards.std().clamp(min=1e-3))
        self.registry_meta = (reg or get_registry()).metadata()
        return self

    def standardize(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.as_tensor(self.x_mean, device=x.device); s = torch.as_tensor(self.x_std, device=x.device)
        return (x - m) / s

    def save(self, path: Any) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Any) -> "FeaturePreprocessor":
        return joblib.load(path)
