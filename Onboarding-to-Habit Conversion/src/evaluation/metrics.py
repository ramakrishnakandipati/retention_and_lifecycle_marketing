"""Evaluation metrics.

$$\\mathrm{ECE}=\\sum_{b=1}^B\\frac{|B_b|}{N}\\,\\big|\\mathrm{acc}(B_b)-\\mathrm{conf}(B_b)\\big|,\\qquad
\\mathrm{Lift}_d=\\frac{\\overline{Y}_{decile\\,d}}{\\overline Y}$$
Brier $=\\frac1N\\sum_i(\\hat p_i-Y_i)^2$; PSI $=\\sum_k(a_k-e_k)\\ln(a_k/e_k)$ for cohort stability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def calibration_bins(y, p, n_bins: int = 10) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -1e-9, 1 + 1e-9
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "conf": float(p[m].mean()), "acc": float(y[m].mean())})
    return pd.DataFrame(rows)


def ece(y, p, n_bins: int = 10) -> float:
    d = calibration_bins(y, p, n_bins)
    return float((d["n"] / d["n"].sum() * (d["acc"] - d["conf"]).abs()).sum())


def decile_lift(y, p) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    df["decile"] = 10 - pd.qcut(df["p"].rank(method="first"), 10, labels=False)  # 1 = highest score
    g = df.groupby("decile").agg(n=("y", "size"), repeat_rate=("y", "mean"), mean_p=("p", "mean")).reset_index()
    g["lift"] = g["repeat_rate"] / df["y"].mean()
    g["cum_capture"] = (g["repeat_rate"] * g["n"]).cumsum() / df["y"].sum()
    return g.sort_values("decile")


def psi(expected, actual, bins: int = 10) -> float:
    e, a = np.asarray(expected), np.asarray(actual)
    edges = np.quantile(e, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e) + 1e-6
    pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    return float(((pa - pe) * np.log(pa / pe)).sum())


def cohort_stability(y, p, t0: pd.Series, train_p) -> pd.DataFrame:
    """Per-month AUC / ECE / PSI vs train score distribution."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "m": pd.to_datetime(t0.values).to_period("M").astype(str)})
    rows = []
    for m, g in df.groupby("m"):
        if len(g) < 200 or g["y"].nunique() < 2:
            continue
        rows.append({"month": m, "n": len(g), "base_rate": g["y"].mean(), "auc": roc_auc_score(g["y"], g["p"]),
                     "ece": ece(g["y"], g["p"]), "psi": psi(train_p, g["p"])})
    return pd.DataFrame(rows)


def summarize(y, p) -> dict:
    y = np.asarray(y)
    d = decile_lift(y, p)
    return {"n": int(len(y)), "base_rate": float(y.mean()), "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "top_decile_lift": float(d["lift"].iloc[0]), "top3_capture": float(d["cum_capture"].iloc[2])}
