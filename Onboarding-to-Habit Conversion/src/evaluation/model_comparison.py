"""Compare every model / calibrator / policy in the flow on the same out-of-time test cohort.

Rank metrics: ROC-AUC, PR-AUC, top-decile lift; probability metrics (Brier, ECE) only where the output is a probability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import decile_lift, ece
from src.models.tabular_scorer import HybridScorer
from src.policy.activation_engine import ActivationEngine
from src.policy.uplift_simulator import simulate


def _row(name, stage, family, y, s, prob: bool, note=""):
    s = np.asarray(s, float)
    return {"model": name, "stage": stage, "family": family, "roc_auc": float(roc_auc_score(y, s)),
            "pr_auc": float(average_precision_score(y, s)), "top_decile_lift": float(decile_lift(y, s)["lift"].iloc[0]),
            "brier": float(brier_score_loss(y, s)) if prob else None, "ece": float(ece(y, s)) if prob else None, "note": note}


def compare_models(X, y_all, tr_i, ca_i, te_i, k, tcfg, seed) -> list[dict]:
    Xtr, Xca, Xte = X.iloc[tr_i], X.iloc[ca_i], X.iloc[te_i]
    ytr, yca, yte = y_all[tr_i], y_all[ca_i], y_all[te_i]
    tab = [c for c in X.columns if not c.startswith("z_seq") and not c.startswith("markov")]
    seq = [c for c in X.columns if c.startswith("z_seq")]
    mk = ["markov_ll1", "markov_ll2"]
    out = [_row("Base rate (no model)", "6 Scorer", "baseline", yte, np.full(len(yte), ytr.mean()) + 1e-9 * np.arange(len(yte)), True,
                "constant train prevalence")]
    out.append(_row("Markov 1st-order LL", "4 Markov", "sequence baseline", yte, Xte["markov_ll1"], False, "AUC<0.5: inverse signal"))
    out.append(_row("Markov 2nd-order LL", "4 Markov", "sequence baseline", yte, Xte["markov_ll2"], False, "AUC<0.5: inverse signal"))
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500))
    lr.fit(Xtr[tab], ytr)
    out.append(_row("Logistic regression (tabular)", "6 Scorer", "linear baseline", yte, lr.predict_proba(Xte[tab])[:, 1], True, "CPU"))

    def gb(cols, name, stage, family, backend="xgboost", cal="platt", raw=False, note=""):
        c = dict(tcfg, calibration=cal)
        s = HybridScorer(c, backend, seed=seed).fit(Xtr.iloc[:k][cols], ytr[:k], Xtr.iloc[k:][cols], ytr[k:], Xca[cols], yca)
        p = s.predict_raw(Xte[cols]) if raw else s.predict_proba(Xte[cols])
        out.append(_row(name, stage, family, yte, p, True, note))

    gb(tab, "XGBoost tabular-only", "6 Scorer", "GBDT (CUDA)", note="Tower 1 only")
    gb(tab + mk, "XGBoost tabular + Markov", "6 Scorer", "GBDT (CUDA)")
    gb(seq, "XGBoost SASRec embedding only", "5 SASRec", "sequence tower", note="Tower 2 only")
    gb(tab + mk + seq, "Hybrid two-tower, raw GBDT", "6 Scorer", "GBDT (CUDA)", raw=True, note="uncalibrated")
    gb(tab + mk + seq, "Hybrid two-tower + Platt", "6 Scorer", "production", cal="platt", note="production default")
    gb(tab + mk + seq, "Hybrid two-tower + Isotonic", "6 Scorer", "GBDT (CUDA)", cal="isotonic")
    gb(tab + mk + seq, "LightGBM hybrid + Platt", "6 Scorer", "GBDT (CPU)", backend="lightgbm", note="CPU fallback")
    return out


def compare_policies(policy_cfg: dict, tdf: pd.DataFrame) -> list[dict]:
    base = ActivationEngine(policy_cfg)
    rows = [{"policy": "No program", "repeat_lift_pct": 0.0, "net_cm": 0.0, "subsidy_saved": 0.0, "note": "control"}]
    for a in ("Replenishment_Nudge", "Service_Recovery"):
        s = simulate(base, tdf, blanket_action=a)
        rows.append({"policy": f"Blanket {a}", "repeat_lift_pct": s["blanket_repeat_lift_pct"], "net_cm": s["net_cm_blanket"],
                     "subsidy_saved": 0.0, "note": "everyone, no guardrail"})
    for name, ov, note in (
            ("Propensity-only router", {"friction_high": 1e9, "min_margin": -1e9}, "ignores friction, no guardrail"),
            ("Propensity x Friction, no guardrail", {"min_margin": -1e9}, "4-quadrant matrix"),
            ("Propensity x Friction + margin guardrail", None, "production policy")):
        s = simulate(ActivationEngine(policy_cfg, ov), tdf)
        rows.append({"policy": name, "repeat_lift_pct": s["repeat_lift_pct"], "net_cm": s["net_cm_policy"],
                     "subsidy_saved": s["subsidy_saved"], "note": note})
    return rows
