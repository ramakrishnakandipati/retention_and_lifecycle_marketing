r"""Uplift evaluation on RCT data: Qini / uplift curves, AUUC, Qini coefficient,
decile calibration, and IPS / Doubly-Robust off-policy evaluation.

$$\hat V_{DR}(\pi)=\frac1n\sum_i\Big[\hat\mu_{\pi(x_i)}(x_i)+\frac{\mathbb{I}(T_i=\pi(x_i))}{\hat e^{\pi}(1-\hat e)^{1-\pi}}(Y_i-\hat\mu_{T_i}(x_i))\Big]$$

Bootstrap confidence intervals are computed on the GPU with torch tensors
(CuPy is used only if it is installed and torch has no CUDA; otherwise numpy).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.utils.gpu_utils import get_device


# ------------------------------------------------------------------ curves
def uplift_curves(score, y, t, n_points: int = 101) -> dict:
    """Cumulative-gain uplift curve and Qini curve on a randomized sample.

    uplift_curve(k) = (mean Y_T@k - mean Y_C@k) * k           (population-scaled cumulative gain)
    qini_curve(k)   = sum Y_T@k - sum Y_C@k * N_T@k / N_C@k
    Both are evaluated at fractions of the ranked population; the random baseline is the straight
    line from 0 to the full-population value.
    """
    score, y, t = map(np.asarray, (score, y, t))
    order = np.argsort(-score, kind="stable")
    y, t = y[order].astype(float), t[order].astype(float)
    n = len(y)
    cT, cC = np.cumsum(t), np.cumsum(1 - t)
    sT, sC = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        mT = np.where(cT > 0, sT / cT, 0.0)
        mC = np.where(cC > 0, sC / cC, 0.0)
        qini = sT - np.where(cC > 0, sC * cT / cC, 0.0)
    k = np.arange(1, n + 1)
    uplift = (mT - mC) * k
    frac = k / n
    grid = np.linspace(0, 1, n_points)
    idx = np.clip((grid * n).astype(int) - 1, 0, n - 1)
    return {
        "fraction": grid,
        "uplift": np.where(grid == 0, 0.0, uplift[idx]),
        "qini": np.where(grid == 0, 0.0, qini[idx]),
        "random_uplift": grid * uplift[-1],
        "random_qini": grid * qini[-1],
        "uplift_full": uplift, "qini_full": qini, "frac_full": frac,
    }


def auuc(curve: dict) -> float:
    """Area under the uplift curve over population fraction [0,1] (same units as Y)."""
    return float(np.trapezoid(curve["uplift"], curve["fraction"]))


def qini_coefficient(curve: dict) -> float:
    """Area between the Qini curve and the random-targeting line."""
    return float(np.trapezoid(curve["qini"] - curve["random_qini"], curve["fraction"]))


def decile_table(score, y, t, n_bins: int = 10, pred_tau=None) -> pd.DataFrame:
    """Observed RCT uplift per score decile (decile 1 = highest score) vs mean predicted tau."""
    df = pd.DataFrame({"score": score, "y": y, "t": t})
    df["pred"] = score if pred_tau is None else pred_tau
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    rows = []
    for d, g in df.groupby("decile", observed=True):
        yt, yc = g.loc[g.t == 1, "y"], g.loc[g.t == 0, "y"]
        se = np.sqrt(yt.var() / max(len(yt), 1) + yc.var() / max(len(yc), 1))
        rows.append({"decile": int(d), "n": len(g), "pred_tau": g["pred"].mean(),
                     "obs_uplift": yt.mean() - yc.mean(), "obs_se": se})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ off-policy evaluation
def ips_scores(pi, y, t, e) -> np.ndarray:
    """Per-customer IPS value contributions for deterministic policy pi (0/1)."""
    pi, y, t, e = map(lambda a: np.asarray(a, dtype=float), (pi, y, t, e))
    p_match = np.where(pi == 1, e, 1 - e)
    return (t == pi) * y / np.clip(p_match, 1e-3, None)


def dr_scores(pi, y, t, e, mu0, mu1) -> np.ndarray:
    """Per-customer doubly-robust value contributions (mean = V_DR(pi))."""
    pi, y, t, e, mu0, mu1 = map(lambda a: np.asarray(a, dtype=float), (pi, y, t, e, mu0, mu1))
    mu_pi = np.where(pi == 1, mu1, mu0)
    mu_t = np.where(t == 1, mu1, mu0)
    p_match = np.where(pi == 1, e, 1 - e)
    return mu_pi + (t == pi) / np.clip(p_match, 1e-3, None) * (y - mu_t)


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile CI of per-customer scores; resampling runs on GPU tensors."""
    dev = get_device()
    v = torch.as_tensor(np.asarray(values, dtype=np.float32), device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    n = v.numel()
    means = torch.empty(n_boot, device=dev)
    chunk = 250
    for i in range(0, n_boot, chunk):
        b = min(chunk, n_boot - i)
        idx = torch.randint(0, n, (b, n), device=dev, generator=g)
        means[i:i + b] = v[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([alpha / 2, 1 - alpha / 2], device=dev))
    return float(v.mean()), float(lo), float(hi)


def bootstrap_metric_ci(score, y, t, fn, n_boot: int = 200, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile CI for a curve metric (AUUC / Qini coef) by resampling customers."""
    rng = np.random.default_rng(seed)
    n = len(score)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        vals.append(fn(uplift_curves(score[i], y[i], t[i], n_points=51)))
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


# ------------------------------------------------------------------ policy comparison
POLICY_NAMES = ["No Offer", "Blanket Discount (Treat All)", "Churn-Risk Targeting", "Naive Uplift (tau_R>0)", "Margin-Aware Guardrailed (pi*)"]


def policy_masks(tau_r, tau_std, p0, margin, gross, ids, discount, g, churn_threshold: float = 0.5) -> dict:
    """The four compared policies (+ no-offer) as 0/1 arrays."""
    from src.policy.guardrails import apply_guardrails
    n = len(ids)
    dec = apply_guardrails(ids, tau_r, tau_std, p0, margin, gross, discount, g)
    return {
        POLICY_NAMES[0]: np.zeros(n),
        POLICY_NAMES[1]: np.ones(n),
        POLICY_NAMES[2]: ((1 - np.asarray(p0)) >= churn_threshold).astype(float),
        POLICY_NAMES[3]: (np.asarray(tau_r) > 0).astype(float),
        POLICY_NAMES[4]: (dec["action"].values == "SEND_OFFER").astype(float),
    }, dec


def evaluate_policies(masks: dict, y, t, e, mu0, mu1, p0, tau_r, gross, discount,
                      true_tau_margin=None, n_boot: int = 1000) -> pd.DataFrame:
    """DR-OPE value / lift (+ bootstrap CI), IPS value, spend, cannibalization and ROI per policy."""
    cost = np.asarray(gross) * discount
    base = dr_scores(np.zeros(len(y)), y, t, e, mu0, mu1)
    rows = []
    for name, pi in masks.items():
        psi = dr_scores(pi, y, t, e, mu0, mu1)
        m, lo, hi = bootstrap_ci(psi - base, n_boot)
        spend = float((pi * (np.asarray(p0) + np.asarray(tau_r)) * cost).sum())
        cannib = float((pi * np.asarray(p0) * cost).sum())
        row = {
            "policy": name, "treat_rate": float(pi.mean()),
            "dr_value_per_customer": float(psi.mean()), "dr_lift_per_customer": m, "lift_ci_lo": lo, "lift_ci_hi": hi,
            "ips_value_per_customer": float(ips_scores(pi, y, t, e).mean()),
            "dr_total_lift": m * len(y), "expected_incentive_spend": spend,
            "cannibalized_margin": cannib,
            "roi": (m * len(y)) / spend if spend > 0 else float("nan"),
        }
        if true_tau_margin is not None:                    # benchmark-only oracle check
            row["oracle_lift_per_customer"] = float((pi * np.asarray(true_tau_margin)).mean())
        rows.append(row)
    return pd.DataFrame(rows)
