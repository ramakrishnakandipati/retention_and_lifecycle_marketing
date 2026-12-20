r"""Time-to-event evaluation.

Concordance: $C=\dfrac{\sum_{i,j}\mathbb I(T_i<T_j)\,\mathbb I(\hat r_i>\hat r_j)\,\delta_i}{\sum_{i,j}\mathbb I(T_i<T_j)\,\delta_i}$ (Harrell; Uno adds IPCW).

IPCW Brier: $\mathrm{BS}(t)=\frac1N\sum_i\Big[\frac{\hat S(t|x_i)^2\,\mathbb I(T_i\le t,\delta_i=1)}{\hat G(T_i)}+\frac{(1-\hat S(t|x_i))^2\,\mathbb I(T_i>t)}{\hat G(t)}\Big]$,
$\mathrm{IBS}=\frac1{t_{\max}}\int_0^{t_{\max}}\mathrm{BS}(t)\,dt$.
"""
from __future__ import annotations

import time as _time
from typing import Any

import numpy as np
from lifelines import KaplanMeierFitter
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc,
                            integrated_brier_score, brier_score)
from sksurv.util import Surv

from src.models.base import BaseSurvivalModel

EVAL_GRID = np.linspace(7, 180, 30)


def to_surv(time: np.ndarray, event: np.ndarray):
    return Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))


def safe_grid(time_tr, time_te, grid=EVAL_GRID) -> np.ndarray:
    """Restrict ``grid`` to the open interval required by IPCW estimators."""
    lo = max(np.min(time_te), 1e-9)
    hi = min(np.max(time_te), np.max(time_tr)) - 1e-6
    return grid[(grid > lo) & (grid < hi)]


def harrell_c(time, event, risk) -> float:
    return float(concordance_index_censored(np.asarray(event, bool), np.asarray(time, float), risk)[0])


def uno_c(y_tr, y_te, risk, tau: float | None = None) -> float:
    tau = tau or float(np.percentile(y_te["time"], 95))
    return float(concordance_index_ipcw(y_tr, y_te, risk, tau=tau)[0])


def evaluate_model(model: BaseSurvivalModel, X_te, time_tr, event_tr, time_te, event_te) -> dict[str, Any]:
    """Full metric bundle for one fitted model."""
    y_tr, y_te = to_surv(time_tr, event_tr), to_surv(time_te, event_te)
    grid = safe_grid(time_tr, time_te)
    t0 = _time.perf_counter()
    S = np.clip(model.predict_survival_function(X_te, grid), 1e-6, 1 - 1e-6)
    risk = model.predict_risk_score(X_te)
    latency_ms_per_1k = (_time.perf_counter() - t0) / len(X_te) * 1e6
    # survival estimates must be non-increasing for IBS
    S = np.minimum.accumulate(S, axis=1)
    auc_t, auc_mean = cumulative_dynamic_auc(y_tr, y_te, risk, grid)
    bs_t = brier_score(y_tr, y_te, S, grid)[1]
    ibs = float(integrated_brier_score(y_tr, y_te, S, grid))
    sel = {int(t): float(np.interp(t, grid, auc_t)) for t in (7, 14, 30, 60, 90, 180) if grid.min() <= t <= grid.max()}
    selb = {int(t): float(np.interp(t, grid, bs_t)) for t in (7, 14, 30, 60, 90, 180) if grid.min() <= t <= grid.max()}
    return {
        "model": model.name, "c_index_harrell": harrell_c(time_te, event_te, risk), "c_index_uno": uno_c(y_tr, y_te, risk),
        "auc_mean": float(auc_mean), "ibs": ibs, "auc_t": sel, "brier_t": selb,
        "latency_ms_per_1k": float(latency_ms_per_1k),
        "auc_curve": {"t": grid.tolist(), "auc": np.asarray(auc_t).tolist()},
    }


def calibration_table(S_at_t: np.ndarray, time, event, t: float, bins: int = 10):
    """Predicted mean S(t) vs Kaplan-Meier observed S(t) within risk-decile bins."""
    q = np.quantile(S_at_t, np.linspace(0, 1, bins + 1))
    q[-1] += 1e-9
    rows = []
    for b in range(bins):
        m = (S_at_t >= q[b]) & (S_at_t < q[b + 1])
        if m.sum() < 20:
            continue
        km = KaplanMeierFitter().fit(np.asarray(time)[m], np.asarray(event)[m])
        rows.append({"bin": b + 1, "n": int(m.sum()), "pred": float(S_at_t[m].mean()),
                     "obs": float(km.predict(t))})
    return rows
