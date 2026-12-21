r"""Off-policy estimators with user-clustered bootstrap CIs (GPU).

With clipped importance weights $w_i=\min\!\big(c_{\max},\,\pi_e(a_i|\mathbf x_i)/\pi_0(a_i|\mathbf x_i)\big)$:

$$\hat V_{\text{IPS}}=\tfrac1N\sum_i w_iR_i,\qquad \hat V_{\text{SNIPS}}=\frac{\sum_i w_iR_i}{\sum_i w_i},\qquad
\hat V_{\text{DM}}=\tfrac1N\sum_i\sum_a\pi_e(a|\mathbf x_i)\hat\mu(\mathbf x_i,a)$$
$$\hat V_{\text{DR}}=\tfrac1N\sum_i\Big[\sum_a\pi_e(a|\mathbf x_i)\hat\mu(\mathbf x_i,a)+w_i\big(R_i-\hat\mu(\mathbf x_i,a_i)\big)\Big]$$

For a deterministic target policy $w_i=\mathbb I(a_i=\pi_e(\mathbf x_i))/\pi_0(a_i|\mathbf x_i)$, recovering the textbook DR form.
Rows of one customer are correlated, so the bootstrap resamples *users* (cluster bootstrap).
"""
from __future__ import annotations

from typing import Any

import torch

ESTIMATORS = ("IPS", "SNIPS", "DM", "DR")


def per_row_terms(pi_e: torch.Tensor, arm: torch.Tensor, pi0: torch.Tensor, R: torch.Tensor, mu_all: torch.Tensor,
                  c_max: float) -> dict[str, torch.Tensor]:
    """Row-level components: weights, clipped weights, DM term, DR term."""
    i = torch.arange(arm.shape[0], device=arm.device)
    w_raw = pi_e[i, arm] / pi0.clamp(min=1e-6)
    w = w_raw.clamp(max=c_max)
    dm = (pi_e * mu_all).sum(1)
    mu_a = mu_all[i, arm]
    return {"w": w, "w_raw": w_raw, "wR": w * R, "dm": dm, "dr": dm + w * (R - mu_a)}


def _agg(terms: dict[str, torch.Tensor], user_inv: torch.Tensor, n_users: int) -> dict[str, torch.Tensor]:
    out = {}
    for k in ("w", "wR", "dm", "dr"):
        out[k] = torch.zeros(n_users, device=user_inv.device, dtype=torch.float64).index_add_(0, user_inv, terms[k].double())
    out["n"] = torch.zeros(n_users, device=user_inv.device, dtype=torch.float64).index_add_(
        0, user_inv, torch.ones_like(terms["w"], dtype=torch.float64))
    return out


def _estimates(s: dict[str, torch.Tensor], dim: int | None = None) -> dict[str, torch.Tensor]:
    tot = {k: (v.sum() if dim is None else v.sum(dim)) for k, v in s.items()}
    return {"IPS": tot["wR"] / tot["n"], "SNIPS": tot["wR"] / tot["w"].clamp(min=1e-9),
            "DM": tot["dm"] / tot["n"], "DR": tot["dr"] / tot["n"]}


@torch.no_grad()
def evaluate_policy(pi_e: torch.Tensor, arm: torch.Tensor, pi0: torch.Tensor, R: torch.Tensor, mu_all: torch.Tensor,
                    user: torch.Tensor, c_max: float = 20.0, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Point estimates + 95% cluster-bootstrap CIs for IPS/SNIPS/DM/DR."""
    terms = per_row_terms(pi_e, arm, pi0, R, mu_all, c_max)
    uniq, inv = torch.unique(user, return_inverse=True)
    U = uniq.numel()
    agg = _agg(terms, inv, U)
    point = _estimates(agg)
    g = torch.Generator(device=arm.device).manual_seed(seed)
    idx = torch.randint(0, U, (n_boot, U), device=arm.device, generator=g)
    boot = _estimates({k: v[idx] for k, v in agg.items()}, dim=1)
    res: dict[str, Any] = {}
    for k in ESTIMATORS:
        lo, hi = torch.quantile(boot[k], torch.tensor([0.025, 0.975], device=arm.device, dtype=boot[k].dtype))
        res[k] = {"estimate": float(point[k]), "ci_low": float(lo), "ci_high": float(hi), "boot_std": float(boot[k].std())}
    w = terms["w"]
    res["diagnostics"] = {"mean_weight": float(w.mean()), "max_weight": float(w.max()),
                          "clipped_frac": float((terms["w_raw"] > c_max).float().mean()),
                          "ess": float(w.sum() ** 2 / (w ** 2).sum().clamp(min=1e-9)), "n_rows": int(arm.numel()),
                          "n_users": int(U)}
    return res
