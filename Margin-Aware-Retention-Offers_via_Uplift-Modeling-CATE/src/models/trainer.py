"""Unified training orchestrator.

Pipeline: load features -> fit baseline/outcome nuisance models -> fit DragonNet, TARNet,
X-Learner, DR-Learner, CausalForestDML on the *observational* train split (early stopping on
obs_val) -> score the RCT validation/test cohorts -> benchmark (AUUC, Qini, DR-OPE, recovery
vs ground truth) -> select the best model on **rct_val** -> persist artifacts.

Ground truth is read only inside :func:`benchmark` (evaluation), never for fitting.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier, XGBRegressor

from src.data.feature_engineering import FEATURES, load_modeling_frame
from src.evaluation import uplift_metrics as um
from src.models.dragonnet_cuda import DragonNetEnsemble
from src.models.meta_learners_gpu import CausalForestDMLGPU, DRLearnerGPU, XLearnerGPU
from src.policy.guardrails import GuardrailConfig, net_margin_cate
from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import cuda_info, log_memory, seed_everything, xgb_params
from src.utils.logger import get_logger

log = get_logger("trainer")


class Nuisance:
    """Shared baseline renewal model P(R=1|T=0,x) and arm-specific net-margin outcome models (for DR-OPE)."""

    def __init__(self, xgb_cfg: dict, seed: int = 42):
        self.p0 = XGBClassifier(**xgb_params(random_state=seed, **xgb_cfg))
        self.mu0 = XGBRegressor(**xgb_params(random_state=seed, **xgb_cfg))
        self.mu1 = XGBRegressor(**xgb_params(random_state=seed, **xgb_cfg))

    def fit(self, df: pd.DataFrame):
        X, t = df[FEATURES].values, df.treatment.values
        self.p0.fit(X[t == 0], df.renewed.values[t == 0])
        self.mu0.fit(X[t == 0], df.net_margin.values[t == 0])
        self.mu1.fit(X[t == 1], df.net_margin.values[t == 1])
        return self

    def predict_p0(self, X):
        return self.p0.predict_proba(X)[:, 1]


class ModelBundle:
    """Everything inference needs: nuisance models + the chosen causal model."""

    def __init__(self, nuisance: Nuisance, model, model_name: str, meta: dict):
        self.nuisance, self.model, self.model_name, self.meta = nuisance, model, model_name, meta

    def predict(self, X: np.ndarray, alpha: float = 0.05) -> dict:
        out = self.model.predict(X, alpha)
        out["p0"] = np.clip(self.nuisance.predict_p0(X), 0.001, 0.999)
        return out


def get_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {s: df[df.split == s].reset_index(drop=True) for s in ["obs_train", "obs_val", "rct_val", "rct_test"]}


def build_models(cfg: dict) -> dict:
    m, seed = cfg["models"], cfg["seed"]
    clip = tuple(cfg["policy"]["propensity_clip"])
    return {
        "DragonNet": DragonNetEnsemble(m["dragonnet"], "dragonnet", seed),
        "TARNet": DragonNetEnsemble(m["dragonnet"], "tarnet", seed),
        "X-Learner": XLearnerGPU(m["xgb"], m["meta_bootstrap"], clip, seed),
        "DR-Learner": DRLearnerGPU(m["xgb"], m["meta_bootstrap"], clip, seed),
        "CausalForestDML": CausalForestDMLGPU(m["xgb"], m["causal_forest"], clip, seed),
    }


def fit_one(name, model, s):
    Xtr, ytr, ttr = s["obs_train"][FEATURES].values, s["obs_train"].renewed.values, s["obs_train"].treatment.values
    if isinstance(model, DragonNetEnsemble):
        v = s["obs_val"]
        return model.fit(Xtr, ytr, ttr, v[FEATURES].values, v.renewed.values, v.treatment.values)
    return model.fit(Xtr, ytr, ttr)


def benchmark(models: dict, nuis: Nuisance, s: dict, cfg: dict, truth: pd.DataFrame) -> tuple[dict, dict]:
    """Score RCT val/test for each model; return metrics dict and cached test predictions."""
    disc = cfg["economics"]["default_discount"]
    g = GuardrailConfig.from_config(cfg, ghost_holdout_pct=cfg["guardrails"]["ghost_holdout_pct"])
    te, va = s["rct_test"], s["rct_val"]
    tr_true = truth.set_index("customer_id")
    metrics, preds = {}, {}
    for name, m in models.items():
        res = {}
        for tag, d in (("val", va), ("test", te)):
            X = d[FEATURES].values
            p = m.predict(X, 0.05)
            p0 = np.clip(nuis.predict_p0(X), 0.001, 0.999)
            M, G = d.margin_per_renewal.values, d.gross_basket_revenue.values
            C = disc * G
            tau_m = net_margin_cate(p["tau"], p0, M, C)
            y, t = d.net_margin.values, d.treatment.values
            cm = um.uplift_curves(tau_m, y, t)
            cr = um.uplift_curves(p["tau"], d.renewed.values, t)
            res[tag] = {"auuc_margin": um.auuc(cm), "qini_margin": um.qini_coefficient(cm),
                        "auuc_renewal": um.auuc(cr), "qini_renewal": um.qini_coefficient(cr)}
            if tag == "test":
                preds[name] = {**p, "p0": p0, "tau_margin": tau_m}
                tt = tr_true.loc[d.customer_id]
                res["test"]["tau_r_corr_truth"] = float(np.corrcoef(p["tau"], tt.tau_r_true)[0, 1])
                res["test"]["tau_r_rmse_truth"] = float(np.sqrt(np.mean((p["tau"] - tt.tau_r_true.values) ** 2)))
                res["test"]["tau_margin_corr_truth"] = float(np.corrcoef(tau_m, tt.tau_margin_true)[0, 1])
                res["test"]["ci95_coverage_tau_r"] = float(np.mean((p["tau_lo"] <= tt.tau_r_true.values) & (tt.tau_r_true.values <= p["tau_hi"])))
                lo, hi = um.bootstrap_metric_ci(tau_m, y, t, um.qini_coefficient, n_boot=100)
                res["test"]["qini_margin_ci95"] = [lo, hi]
            mu0, mu1 = nuis.mu0.predict(X), nuis.mu1.predict(X)
            masks, _ = um.policy_masks(p["tau"], p["tau_std"], p0, M, G, d.customer_id.values, disc, g, cfg["policy"]["churn_threshold"])
            pol = um.evaluate_policies(masks, y, t, np.full(len(d), cfg["data"]["rct_treat_prob"]), mu0, mu1, p0, p["tau"], G, disc,
                                       tr_true.loc[d.customer_id].tau_margin_true.values if tag == "test" else None,
                                       n_boot=500 if tag == "test" else 100)
            res[tag]["policy_pi_star"] = pol[pol.policy == um.POLICY_NAMES[4]].iloc[0].to_dict()
            if tag == "test":
                res["test"]["policies"] = pol.to_dict("records")
        res["train_seconds"] = float(m.train_seconds)
        res["device"] = "cuda" if cuda_info()["cuda"] else "cpu"
        metrics[name] = res
        log.info("benchmarked", extra={"ctx": {"model": name, "train_s": round(m.train_seconds, 1),
                                               "qini_val": round(res["val"]["qini_margin"], 1),
                                               "corr_truth": round(res["test"]["tau_r_corr_truth"], 3)}})
    return metrics, preds


def main(fast: bool = False) -> dict:
    cfg = load_config()
    seed_everything(cfg["seed"])
    if fast:
        cfg = json.loads(json.dumps(cfg))
        cfg["models"]["dragonnet"].update(ensemble_size=2, epochs=25)
        cfg["models"]["causal_forest"]["n_estimators"] = 148
        cfg["models"]["meta_bootstrap"] = 3
    df = load_modeling_frame()
    truth = pd.read_parquet(output_dir("data") / "ground_truth.parquet")
    s = get_splits(df)
    log.info("start_training", extra={"ctx": {**cuda_info(), "n_train": len(s["obs_train"])}})
    nuis = Nuisance(cfg["models"]["xgb"], cfg["seed"]).fit(s["obs_train"])
    models = build_models(cfg)
    for name, m in models.items():
        t0 = time.time()
        fit_one(name, m, s)
        log.info("trained", extra={"ctx": {"model": name, "seconds": round(time.time() - t0, 1)}})
        log_memory(log, name)

    metrics, preds = benchmark(models, nuis, s, cfg, truth)
    best = max(metrics, key=lambda k: metrics[k]["val"]["policy_pi_star"]["dr_lift_per_customer"])   # selection on rct_val only
    log.info("best_model", extra={"ctx": {"best": best, "selected_on": "rct_val DR-OPE net-margin lift of the guardrailed policy pi*"}})

    mdir = output_dir("models")
    joblib.dump(nuis, mdir / "nuisance.joblib")
    for name, m in models.items():
        if isinstance(m, DragonNetEnsemble):
            torch.save(m.state(), mdir / f"{name.lower()}.pt")
        else:
            joblib.dump(m, mdir / f"{name.lower().replace('-', '_')}.joblib")
    meta = {"best_model": best, "selected_on": "rct_val DR-OPE net-margin lift of the guardrailed policy pi*", "features": FEATURES, "cuda": cuda_info(),
            "discount": cfg["economics"]["default_discount"], "fast_mode": fast}
    (mdir / "registry.json").write_text(json.dumps(meta, indent=2, default=str))

    # score every customer with the best model (for the dashboard); labels/truth excluded
    allp = models[best].predict(df[FEATURES].values, 0.05)
    p0 = np.clip(nuis.predict_p0(df[FEATURES].values), 0.001, 0.999)
    sc = pd.DataFrame({"customer_id": df.customer_id, "split": df.split, "tau_r": allp["tau"], "tau_r_lo": allp["tau_lo"],
                       "tau_r_hi": allp["tau_hi"], "tau_r_std": allp["tau_std"], "p0": p0})
    sc.to_parquet(output_dir("data") / "scores_best.parquet", index=False)
    pd.DataFrame({"customer_id": s["rct_test"].customer_id, **{f"{n}__{k}": v[k] for n, v in preds.items() for k in ("tau", "tau_std", "tau_margin")}}) \
        .to_parquet(output_dir("data") / "rct_test_predictions.parquet", index=False)

    out = {"best_model": best, "selection_rule": "highest DR-OPE net-margin lift of the guardrailed policy pi* on the RCT validation cohort (not the test cohort)",
           "metrics_reported_on": "RCT test cohort", "n_test": len(s["rct_test"]), "cuda": cuda_info(),
           "discount_evaluated": cfg["economics"]["default_discount"], "models": metrics,
           "history_dragonnet": models["DragonNet"].history}
    (output_dir("metrics") / "model_comparison.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    import sys
    # re-import so pickled classes resolve as src.models.trainer.* (not __main__.*)
    from src.models.trainer import main as _main
    _main(fast="--fast" in sys.argv)
