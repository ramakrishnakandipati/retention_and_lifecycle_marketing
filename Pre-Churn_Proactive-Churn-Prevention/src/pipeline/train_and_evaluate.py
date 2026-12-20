"""End-to-end orchestrator: data -> features -> train -> evaluate -> guardrail simulation -> plots/metrics.

Usage:  python -m src.pipeline.train_and_evaluate [--n 50000] [--quick] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.model_selection import train_test_split

from src.data.synthetic_generator import generate
from src.decision_engine.guardrails import GuardrailConfig, pareto_frontier, simulate_policy
from src.evaluation.survival_metrics import calibration_table, evaluate_model
from src.features.survival_features import DISPLAY, FEATURE_COLS, FeaturePreprocessor, compute_features, enrich_sentiment
from src.models.cox_rsf import CoxPHModel, RSFModel
from src.models.deepsurv_gpu import DeepHitGPU, DeepSurvGPU
from src.models.ensemble_calibrator import EnsembleCalibrator
from src.models.xgb_survival_gpu import XGBSurvivalGPU
from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import gpu_status, log_gpu_telemetry
from src.utils.llm_client import LocalLLM
from src.utils.logger import get_logger

log = get_logger("pipeline")


def _jdump(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def build_models(cfg: dict, quick: bool, prefer_cuda: bool) -> dict[str, Any]:
    m = cfg["models"]
    q = (lambda v, small: small if quick else v)
    return {
        "cox_ph": CoxPHModel(**m["cox"]),
        "rsf": RSFModel(n_estimators=q(m["rsf"]["n_estimators"], 30), min_samples_leaf=m["rsf"]["min_samples_leaf"],
                        max_samples=q(m["rsf"]["max_samples"], 3000), seed=cfg["seed"]),
        "xgb_cox": XGBSurvivalGPU("cox", n_rounds=q(m["xgb_cox"]["n_rounds"], 120), prefer_cuda=prefer_cuda,
                                  **{k: v for k, v in m["xgb_cox"].items() if k != "n_rounds"}),
        "xgb_aft": XGBSurvivalGPU("aft", n_rounds=q(m["xgb_aft"]["n_rounds"], 120), prefer_cuda=prefer_cuda,
                                  **{k: v for k, v in m["xgb_aft"].items() if k != "n_rounds"}),
        "deepsurv": DeepSurvGPU(**{**m["deepsurv"], "epochs": q(m["deepsurv"]["epochs"], 12)}, prefer_cuda=prefer_cuda,
                                mixed_precision=cfg["gpu"]["mixed_precision"]),
        "deephit": DeepHitGPU(**{**m["deephit"], "epochs": q(m["deephit"]["epochs"], 10)}, prefer_cuda=prefer_cuda,
                              mixed_precision=cfg["gpu"]["mixed_precision"]),
    }


def _km_plot(df: pd.DataFrame, by: pd.Series, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g in sorted(by.dropna().unique(), key=str):
        m = (by == g).to_numpy()
        KaplanMeierFitter().fit(df.duration[m], df.event[m], label=f"{g} (n={m.sum():,})").plot_survival_function(ax=ax, ci_show=False)
    ax.set(title=title, xlabel="Days", ylabel="S(t)", ylim=(0, 1.02))
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_plots(df: pd.DataFrame, F: pd.DataFrame, te_models: dict, X_te, te_df, results: list[dict], hr: pd.DataFrame,
               frontier: pd.DataFrame, best_model, xgb_cox) -> None:
    plots, fviz = output_dir("plots"), output_dir("feature_visualizations")
    d = df.assign(**{c: F[c] for c in FEATURE_COLS})
    _km_plot(d, d.vertical, "Kaplan-Meier by vertical", plots / "km_by_vertical.png")
    _km_plot(d, pd.qcut(d.ipt_ratio, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]), "KM by IPT-ratio quartile", plots / "km_by_ipt_ratio.png")
    _km_plot(d, pd.qcut(d.points_redemption_dormancy_days, 4, labels=["Q1 active", "Q2", "Q3", "Q4 dormant"]),
             "KM by points dormancy", plots / "km_by_dormancy.png")
    _km_plot(d, pd.cut(d.post_stay_support_sentiment, [-1.01, -.2, .2, 1.01], labels=["negative", "neutral", "positive"]),
             "KM by support sentiment", plots / "km_by_sentiment.png")
    # hazard trajectories for 3 risk-profile customers
    order = np.argsort(best_model.predict_risk_score(X_te))
    pick = {"low risk": order[len(order) // 20], "median": order[len(order) // 2], "high risk": order[-len(order) // 20]}
    grid = np.arange(1, 181.0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, i in pick.items():
        x = X_te.iloc[[i]]
        ax[0].plot(grid, best_model.predict_survival_function(x, grid)[0], label=k)
        ax[1].plot(grid, best_model.predict_hazard(x, grid)[0], label=k)
    ax[0].axhline(0.65, ls="--", c="gray")
    ax[0].set(title="Individual survival S(t|x)", xlabel="Days"); ax[1].set(title="Hazard h(t|x)", xlabel="Days")
    ax[0].legend(); fig.tight_layout(); fig.savefig(plots / "hazard_trajectories.png", dpi=130); plt.close(fig)
    # calibration at 90d
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, m in te_models.items():
        S90 = m.predict_survival_function(X_te, np.array([90.0]))[:, 0]
        tab = pd.DataFrame(calibration_table(S90, te_df.duration, te_df.event, 90.0))
        ax.plot(tab.pred, tab.obs, "o-", ms=3, label=name)
    ax.plot([0, 1], [0, 1], "k--"); ax.set(title="Calibration @ 90d", xlabel="Predicted S", ylabel="Observed (KM)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(plots / "calibration_90d.png", dpi=130); plt.close(fig)
    # benchmark bars
    r = pd.DataFrame(results).set_index("model")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, c, t in zip(ax, ["c_index_uno", "ibs", "auc_mean"], ["Uno C-index", "IBS (lower better)", "Mean AUC(t)"]):
        r[c].plot.barh(ax=a, title=t); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(plots / "model_benchmark.png", dpi=130); plt.close(fig)
    # uplift frontier
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for pol, g in frontier.groupby("policy"):
        ax.plot(g.spend, g.net_margin, "o-", label=pol)
    ax.set(title="Pareto frontier: spend vs realised net margin", xlabel="Promo spend", ylabel="Net margin"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(plots / "uplift_frontier.png", dpi=130); plt.close(fig)
    # forest plot
    h = hr.sort_values("hazard_ratio")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    y = np.arange(len(h))
    ax.errorbar(h.hazard_ratio, y, xerr=[h.hazard_ratio - h.hr_lower_95, h.hr_upper_95 - h.hazard_ratio], fmt="o", capsize=3)
    ax.axvline(1, ls="--", c="gray"); ax.set_yticks(y, [DISPLAY.get(f, f) for f in h.feature]); ax.set_xscale("log")
    ax.set(title="Cox hazard ratios (per 1 SD) with 95% CI"); fig.tight_layout()
    fig.savefig(fviz / "cox_hazard_ratio_forest.png", dpi=130); plt.close(fig)
    # IPT distribution
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for ev, lab in [(1, "churned"), (0, "censored")]:
        ax.hist(d.ipt_ratio[d.event == ev].clip(upper=6), bins=50, alpha=.55, density=True, label=lab)
    ax.set(title="IPT ratio distribution", xlabel="ipt_ratio"); ax.legend(); fig.tight_layout()
    fig.savefig(fviz / "ipt_ratio_distribution.png", dpi=130); plt.close(fig)
    # importance (SHAP on XGB-Cox, gain fallback)
    try:  # native XGBoost TreeSHAP (the `shap` package crashes interpreter shutdown on this Windows/CUDA stack)
        import xgboost as xgb

        sub = X_te.iloc[:2000]
        contrib = xgb_cox.booster.predict(xgb.DMatrix(sub[xgb_cox.columns].to_numpy(np.float32)), pred_contribs=True)
        imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=xgb_cox.columns)
        kind = "mean |SHAP|"
    except Exception as exc:  # pragma: no cover
        log.warning("SHAP contribs failed (%s); using gain importance", exc)
        imp, kind = xgb_cox.feature_importance(), "gain"
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([DISPLAY.get(i, i) for i in imp.index], imp.values); ax.set(title=f"XGB-Cox feature importance ({kind})")
    fig.tight_layout(); fig.savefig(fviz / "shap_survival_importance.png", dpi=130); plt.close(fig)
    imp.to_csv(output_dir("metrics") / "feature_importance.csv", header=["importance"])


def run(n: int | None = None, quick: bool = False, seed: int | None = None) -> dict[str, Any]:
    t_start = time.time()
    cfg = load_config()
    seed = cfg["seed"] if seed is None else seed
    n = n or (8000 if quick else cfg["data"]["n_episodes"])
    out = output_dir()
    gpu = log_gpu_telemetry("pipeline")
    prefer = cfg["gpu"]["prefer_cuda"]

    log.info("Generating %d episodes (quick=%s)", n, quick)
    raw = generate(n, seed)
    log.info("censoring rate = %.3f", 1 - raw.event.mean())
    sent, smeta = enrich_sentiment(raw, LocalLLM(), seed=seed)
    log.info("sentiment: %s", smeta)
    F = compute_features(raw, sent)

    idx = np.arange(n)
    tr_i, rest = train_test_split(idx, test_size=0.30, stratify=raw.event, random_state=seed)
    va_i, te_i = train_test_split(rest, test_size=0.50, stratify=raw.event.iloc[rest], random_state=seed)
    pre = FeaturePreprocessor().fit(F.iloc[tr_i])
    X = pre.transform(F)
    pre.save(out / "models" / "preprocessor.joblib")
    split = np.empty(n, object); split[tr_i], split[va_i], split[te_i] = "train", "val", "test"
    full = pd.concat([raw.drop(columns=[c for c in raw if c.startswith("app_d") or c in F.columns] + ["true_event_time"]), F], axis=1)
    full["split"] = split
    full.to_parquet(out / "data" / "dataset.parquet", index=False)
    for s in ("train", "val", "test"):
        full[full.split == s].to_csv(out / "data" / f"{s}.csv", index=False)
    raw.iloc[te_i].to_parquet(out / "data" / "test_raw.parquet", index=False)  # keeps ground truth + app series

    T, E = raw.duration.to_numpy(), raw.event.to_numpy()
    Xtr, Xva, Xte = X.iloc[tr_i], X.iloc[va_i], X.iloc[te_i]
    models = build_models(cfg, quick, prefer)
    results, files, timings = [], {}, {}
    for name, m in models.items():
        t0 = time.time()
        log.info("training %s ...", name)
        m.fit(Xtr, T[tr_i], E[tr_i], Xva, T[va_i], E[va_i])
        timings[name] = time.time() - t0
        path = out / "models" / (f"{name}.pt" if name in ("deepsurv", "deephit") else f"{name}.joblib")
        m.save(str(path)); files[name] = path.name
    ens = EnsembleCalibrator({k: models[k] for k in ("xgb_cox", "xgb_aft", "deepsurv", "deephit", "cox_ph", "rsf")})
    ens.fit(Xtr, T[tr_i], E[tr_i], Xva, T[va_i], E[va_i])
    log.info("ensemble weights=%s gamma=%.2f", {k: round(v, 3) for k, v in ens.weights.items()}, ens.gamma)
    all_models = {**models, "ensemble": ens}
    for name, m in all_models.items():
        r = evaluate_model(m, Xte, T[tr_i], E[tr_i], T[te_i], E[te_i])
        r["train_seconds"] = timings.get(name, float(sum(timings.values())))
        r["device"] = getattr(m, "device", "cpu").__str__() if name != "ensemble" else "mixed"
        results.append(r)
        log.info("%-9s C_uno=%.4f C_h=%.4f IBS=%.4f AUC=%.4f", name, r["c_index_uno"], r["c_index_harrell"], r["ibs"], r["auc_mean"])
    best = min((r for r in results), key=lambda r: r["ibs"])["model"]
    best_model = all_models[best]

    np.save(out / "models" / "risk_reference.npy", np.sort(best_model.predict_risk_score(Xte)))
    hr = models["cox_ph"].hazard_ratio_table()
    hr.to_csv(out / "metrics" / "cox_hazard_ratios.csv", index=False)

    te_df = raw.iloc[te_i].reset_index(drop=True)
    X_te_r = Xte.reset_index(drop=True)
    gcfg = GuardrailConfig.from_config()
    sim = simulate_policy(best_model, X_te_r, te_df, gcfg)
    decisions = sim.pop("decisions")
    frontier = pareto_frontier(best_model, X_te_r, te_df, cfg=gcfg)
    frontier.to_csv(out / "metrics" / "pareto_frontier.csv", index=False)
    camp = pd.concat([te_df[["customer_id", "vertical", "predicted_ltv_net_margin"]], decisions], axis=1)
    camp.to_csv(out / "metrics" / "campaign_export.csv", index=False)
    _jdump(sim, out / "metrics" / "guardrail_simulation.json")
    log.info("policy: tenure lift (targeted)=%.1f%% | promo spend saved vs naive=%.1f%%", sim["tenure_lift_pct"], sim["promo_spend_saved_pct"])

    br = next(r for r in results if r["model"] == best)
    narrative = LocalLLM().executive_narrative({
        "n_save": sim["survival_policy"]["n_treated"], "pct_save": sim["survival_policy"]["pct_treated"],
        "tenure_lift_pct": sim["tenure_lift_pct"], "spend_saved_pct": sim["promo_spend_saved_pct"],
        "best_model": best, "c_index": br["c_index_uno"], "ibs": br["ibs"]})
    _jdump(narrative, out / "metrics" / "executive_narrative.json")

    metrics = {"models": results, "best_model": best, "n_episodes": n, "censoring_rate": float(1 - E.mean()),
               "ensemble": ens.spec(), "gpu": gpu_status(), "sentiment": smeta, "quick": quick,
               "elapsed_seconds": time.time() - t_start}
    _jdump(metrics, out / "metrics" / "model_comparison.json")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("auc_curve", "auc_t", "brier_t")} for r in results]).to_csv(
        out / "metrics" / "model_comparison.csv", index=False)
    _jdump({"feature_cols": FEATURE_COLS, "files": files, "ensemble": ens.spec(), "best_model": best,
            "versions": {k: m.version for k, m in models.items()}, "created": time.strftime("%Y-%m-%dT%H:%M:%S")},
           out / "models" / "registry.json")
    make_plots(raw, F, {k: all_models[k] for k in ("cox_ph", "xgb_cox", "deepsurv", "ensemble")}, Xte, te_df, results, hr,
               frontier, best_model, models["xgb_cox"])
    log.info("done in %.1fs -> %s", time.time() - t_start, out)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    run(a.n, a.quick, a.seed)


if __name__ == "__main__":
    main()
