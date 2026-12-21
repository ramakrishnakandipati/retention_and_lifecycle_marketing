"""Single-command orchestrator:
data gen -> leakage-safe features -> GPU Markov -> GPU SASRec -> GPU XGBoost + calibration -> SHAP -> policy -> artifacts.

Usage: python run_end_to_end.py [--n-customers 60000] [--quick] [--backend xgboost|lightgbm]
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score

import warnings
warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data.schema import V  # noqa: E402
from src.data.synthetic_generator import generate  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation.model_comparison import compare_models, compare_policies  # noqa: E402
from src.features.assemble import assemble  # noqa: E402
from src.flow_report import build_trace, pick_examples  # noqa: E402
from src.features.temporal_splitter import apply_obs_cutoff, assert_no_leakage, build_target, time_split  # noqa: E402
from src.models import sequence_encoder as se  # noqa: E402
from src.models.explainer import Explainer  # noqa: E402
from src.models.markov_baseline import MarkovBaseline  # noqa: E402
from src.models.tabular_scorer import HybridScorer  # noqa: E402
from src.policy.activation_engine import ActivationEngine  # noqa: E402
from src.policy.uplift_simulator import simulate  # noqa: E402
from src.utils.config import METRICS, MODELS, PLOTS, ensure_dirs, load_config  # noqa: E402
from src.utils.gpu_manager import log_gpu  # noqa: E402
from src.utils.llm_client import LocalQwenClient  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("pipeline")


def jdump(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def run(n_customers: int | None = None, quick: bool = False, backend: str | None = None) -> dict:
    t_start = time.time()
    ensure_dirs()
    cfg = load_config()
    gpu = log_gpu()
    seed, obs_h, tgt_d = cfg["seed"], cfg["windows"]["obs_hours"], cfg["windows"]["target_days"]
    n = n_customers or (8000 if quick else cfg["data"]["n_customers"])
    L = cfg["data"]["max_seq_len"]
    seq_cfg = dict(cfg["sequence_encoder"])
    if quick:
        seq_cfg["epochs"] = 2

    # 1. data -----------------------------------------------------------------
    log.info(f"[1/9] generating {n:,} first-time customers")
    data = generate(n, seed, cfg["data"]["start_date"], cfg["data"]["n_cohort_days"], tuple(cfg["data"]["domain_mix"]))
    cust = data["customers"]

    # 2. leakage-safe observation set + target ---------------------------------
    log.info("[2/9] applying T0+48h cutoff, building target, out-of-time split")
    raw_ev = data["events"]
    obs = apply_obs_cutoff(data, obs_h)
    assert_no_leakage(obs, obs_h)
    y = build_target(data["orders"], cust, obs_h, tgt_d)
    split = time_split(cust, cfg["split"]["train_frac"], cfg["split"]["calib_frac"])
    audit = {
        "obs_hours": obs_h, "target_days": tgt_d, "n_customers": int(n),
        "raw_events": int(len(raw_ev)), "obs_events": int(len(obs["events"])),
        "events_dropped_post_cutoff": int(len(raw_ev) - len(obs["events"])),
        "max_obs_event_hour": float(obs["events"]["hours_since_t0"].max()),
        "installs_hidden_post_cutoff": int((data["customers"]["app_install_hour"] > obs_h).sum()),
        "target_matches_generator_truth": float((y.values == cust.set_index("customer_id").loc[y.index, "latent_repeat_flag"].values).mean()),
        "split_t0_ranges": {k: [str(cust.set_index("customer_id").loc[v, "t0"].min()), str(cust.set_index("customer_id").loc[v, "t0"].max())] for k, v in split.items()},
        "split_sizes": {k: int(len(v)) for k, v in split.items()},
        "leakage_assertions_passed": True,
    }
    bins = np.arange(0, 172, 4)
    audit["raw_event_hour_hist"] = {"edges": bins.tolist(), "counts": np.histogram(raw_ev["hours_since_t0"], bins)[0].tolist()}
    jdump(audit, METRICS / "leakage_audit.json")

    ids = obs["customers"]["customer_id"].values
    pos = pd.Series(np.arange(len(ids)), index=ids)
    tr_i, ca_i, te_i = (pos.loc[split[k]].values for k in ("train", "calib", "test"))

    # 3. Markov baseline (GPU) --------------------------------------------------
    from src.features.sequence_builder import build_sequences
    toks_all = build_sequences(obs["events"], ids, L)
    log.info("[3/9] fitting GPU Markov baseline (1st/2nd order)")
    markov = MarkovBaseline(V, cfg["markov"]["alpha"]).fit(toks_all[tr_i])

    # 4. SASRec pretraining (GPU, label-free, train cohort only) ---------------
    log.info("[4/9] pretraining SASRec on GPU (bf16 autocast)")
    encoder, hist = se.pretrain(toks_all[tr_i], seq_cfg, V, L, seed=seed)
    next_acc = se.next_action_accuracy(encoder, toks_all[te_i])

    # 5. features ----------------------------------------------------------------
    log.info("[5/9] assembling [tab || friction || z_seq || markov] matrix")
    X, toks = assemble(obs, markov, encoder, L)
    yv = y.loc[X.index].values
    Xtr, Xca, Xte = X.iloc[tr_i], X.iloc[ca_i], X.iloc[te_i]
    ytr, yca, yte = yv[tr_i], yv[ca_i], yv[te_i]

    # 6. scorer + calibration -----------------------------------------------------
    log.info("[6/9] training GPU GBDT scorer + calibration")
    tcfg = dict(cfg["tabular"])
    if quick:
        tcfg["xgb"] = {**tcfg["xgb"], "n_estimators": 150}
    k = int(len(Xtr) * 0.88)                                   # early-stop slice = latest 12% of train cohort
    scorer = HybridScorer(tcfg, backend, seed=seed).fit(Xtr.iloc[:k], ytr[:k], Xtr.iloc[k:], ytr[k:], Xca, yca)
    p_raw, p = scorer.predict_raw(Xte), scorer.predict_proba(Xte)

    # ablations: tab-only and tab+markov (same recipe)
    def quick_auc(cols):
        s = HybridScorer(tcfg, backend, seed=seed).fit(Xtr.iloc[:k][cols], ytr[:k], Xtr.iloc[k:][cols], ytr[k:], Xca[cols], yca)
        return float(roc_auc_score(yte, s.predict_proba(Xte[cols])))
    tab_cols = [c for c in X.columns if not c.startswith("z_seq") and not c.startswith("markov")]
    ablation = {
        "markov_1st_only_auc": float(roc_auc_score(yte, X["markov_ll1"].iloc[te_i])),
        "markov_2nd_only_auc": float(roc_auc_score(yte, X["markov_ll2"].iloc[te_i])),
        "tabular_only_auc": quick_auc(tab_cols),
        "tabular_plus_markov_auc": quick_auc(tab_cols + ["markov_ll1", "markov_ll2"]),
        "hybrid_two_tower_auc": float(roc_auc_score(yte, p)),
    }

    # 7. evaluation ---------------------------------------------------------------
    log.info("[7/9] evaluating")
    rep = M.summarize(yte, p)
    rep["ece_uncalibrated"] = M.ece(yte, p_raw)
    rep["brier_uncalibrated"] = float(((p_raw - yte) ** 2).mean())
    rep["seq_next_action_acc"] = next_acc
    rep["seq_pretrain_loss"] = hist
    rep["ablation"] = ablation
    rep["by_domain"] = {d: M.summarize(yte[m], p[m]) for d in ("ecommerce", "hospitality")
                        for m in [(X["is_hospitality"].iloc[te_i].values == (d == "hospitality"))]}
    rep["calibration"] = scorer.calibration
    cb = M.calibration_bins(yte, p)
    dl = M.decile_lift(yte, p)
    cs = M.cohort_stability(yte, p, cust.set_index("customer_id").loc[X.index[te_i], "t0"], scorer.predict_proba(Xtr))
    cb.to_csv(METRICS / "calibration_bins.csv", index=False)
    dl.to_csv(METRICS / "decile_lift.csv", index=False)
    cs.to_csv(METRICS / "cohort_stability.csv", index=False)
    M.calibration_bins(yte, p_raw).to_csv(METRICS / "calibration_bins_uncalibrated.csv", index=False)
    pr, rc, _ = precision_recall_curve(yte, p)
    fpr, tpr, _ = roc_curve(yte, p)
    step = max(1, len(pr) // 400)
    jdump({"precision": pr[::step].tolist(), "recall": rc[::step].tolist(),
           "fpr": fpr[::max(1, len(fpr) // 400)].tolist(), "tpr": tpr[::max(1, len(tpr) // 400)].tolist()}, METRICS / "curves.json")

    # 8. SHAP -------------------------------------------------------------------------
    log.info("[8/9] TreeSHAP (GPU) + friction index")
    ex = Explainer(scorer)
    phi, phi0 = ex.shap(Xte)
    fi, ai = ex.friction_index(phi), ex.affinity_index(phi)
    gi = ex.global_importance(phi)
    gi.to_csv(METRICS / "shap_global.csv", index=False)
    rep["shap_additivity_max_err"] = float(np.abs(phi.sum(1) + phi0 - scorer.margin(Xte)).max())

    # 9. policy -------------------------------------------------------------------------
    log.info("[9/9] policy simulation")
    tdf = pd.DataFrame({"p": p, "friction_index": fi, "margin_pct": Xte["margin_pct"].values,
                        "pltv_est": Xte["pltv_est"].values,
                        "domain": np.where(Xte["is_hospitality"].values == 1, "hospitality", "ecommerce")})
    tdf.to_parquet(METRICS / "test_scores.parquet")
    engine = ActivationEngine(cfg["policy"])
    sim = simulate(engine, tdf)
    sim.pop("decisions")
    grid = []
    for ph in np.unique(np.round(np.quantile(p, np.linspace(0.3, 0.9, 7)), 3)):
        for fh in np.unique(np.round(np.quantile(fi, np.linspace(0.3, 0.9, 7)), 3)):
            s = simulate(ActivationEngine(cfg["policy"], {"p_high": float(ph), "friction_high": float(fh)}), tdf)
            grid.append({"p_high": float(ph), "friction_high": float(fh), "net_cm": s["net_cm_policy"],
                         "lift_pct": s["repeat_lift_pct"]})
    pd.DataFrame(grid).to_csv(METRICS / "policy_roi_grid.csv", index=False)
    jdump(sim, METRICS / "policy_report.json")
    rep["friction_index_quantiles"] = {str(q): float(np.quantile(fi, q)) for q in (0.25, 0.5, 0.75, 0.9)}
    rep["propensity_quantiles"] = {str(q): float(np.quantile(p, q)) for q in (0.25, 0.5, 0.75, 0.9)}

    # embedding projection for the UI
    sub = np.random.default_rng(seed).choice(len(te_i), min(4000, len(te_i)), replace=False)
    z = X[[f"z_seq_{j}" for j in range(32)]].iloc[te_i].values[sub]
    try:
        import umap
        xy, method = umap.UMAP(n_components=2, random_state=seed).fit_transform(z), "UMAP"
    except Exception:
        xy, method = PCA(2, random_state=seed).fit_transform(z), "PCA"
    pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "repeat": yte[sub], "p": p[sub],
                  "domain": tdf["domain"].values[sub], "method": method}).to_parquet(METRICS / "embedding_2d.parquet")
    # cohort feature table for the data explorer (observation-window features only)
    ex_df = X[tab_cols + ["markov_ll1"]].copy()
    ex_df["domain"] = np.where(ex_df["is_hospitality"] == 1, "hospitality", "ecommerce")
    ex_df["y"] = yv
    ex_df.sample(min(30000, len(ex_df)), random_state=seed).to_parquet(METRICS / "cohort_features.parquet")

    # LLM executive diagnostic (falls back to template)
    llm = LocalQwenClient(timeout=30)
    diag = llm.diagnose({k_: rep[k_] for k_ in ("pr_auc", "roc_auc", "brier", "ece", "base_rate", "top_decile_lift")}
                        | {"repeat_lift_pct": sim["repeat_lift_pct"], "net_cm_policy": sim["net_cm_policy"]})
    rep["llm_diagnostic"] = diag

    # model + policy comparison across the whole flow
    jdump({"models": compare_models(X, yv, tr_i, ca_i, te_i, k, tcfg, seed), "policies": compare_policies(cfg["policy"], tdf)},
          METRICS / "model_comparison.json")

    # end-to-end flow report: per-stage metrics + worked examples -------------------------
    te_ids = X.index[te_i].values
    dom_te = tdf["domain"].values
    examples = [build_trace(e, data=data, obs=obs, X=X, Xte=Xte, te_ids=te_ids, p=p, p_raw=p_raw, phi=phi, fi=fi, ai=ai,
                            scorer=scorer, explainer=ex, engine=engine, llm=llm, markov_mean=markov.mean_ll1, obs_h=obs_h)
                for e in pick_examples(dom_te, p, fi)]
    cd = cust.groupby("domain")["latent_repeat_flag"].agg(["size", "mean"])
    ba = pd.DataFrame(sim["by_action"]).set_index("action")
    stages = {
        "1_data": {"customers": int(n), "ecommerce": int(cd.loc["ecommerce", "size"]), "hospitality": int(cd.loc["hospitality", "size"]),
                   "orders": int(len(data["orders"])), "raw_events": int(len(raw_ev)),
                   "repeat_rate_ecommerce": float(cd.loc["ecommerce", "mean"]), "repeat_rate_hospitality": float(cd.loc["hospitality", "mean"])},
        "2_cutoff": {k_: audit[k_] for k_ in ("raw_events", "obs_events", "events_dropped_post_cutoff", "max_obs_event_hour",
                                              "installs_hidden_post_cutoff", "target_matches_generator_truth")} | {"split_sizes": audit["split_sizes"]},
        "3_features": {"tabular_friction_features": len(tab_cols), "model_matrix_columns": int(X.shape[1]),
                       "mean_events_48h": float(X["n_events_48h"].mean()), "share_app_installed_48h": float(X["app_installed_48h"].mean()),
                       "share_late": float(X["late_flag"].mean()), "share_issue_reported": float(X["issue_reported"].mean())},
        "4_markov": {"train_mean_ll_1st": markov.mean_ll1, "train_mean_ll_2nd": markov.mean_ll2,
                     "auc_1st_alone": ablation["markov_1st_only_auc"], "auc_2nd_alone": ablation["markov_2nd_only_auc"]},
        "5_sasrec": {"epochs": seq_cfg["epochs"], "ce_first_epoch": hist[0], "ce_last_epoch": hist[-1],
                     "next_action_acc_test": next_acc, "embedding_dim": 32,
                     "params": int(sum(q.numel() for q in encoder.parameters()))},
        "6_scorer": {"backend": scorer.backend, "boosting_rounds": scorer.n_iter, "calibration": scorer.calibration,
                     "roc_auc": rep["roc_auc"], "pr_auc": rep["pr_auc"], "brier": rep["brier"], "ece_calibrated": rep["ece"],
                     "ece_raw": rep["ece_uncalibrated"], "tabular_only_auc": ablation["tabular_only_auc"],
                     "hybrid_auc": ablation["hybrid_two_tower_auc"]},
        "7_shap": {"additivity_max_err": rep["shap_additivity_max_err"], "friction_index_p50": rep["friction_index_quantiles"]["0.5"],
                   "friction_index_p90": rep["friction_index_quantiles"]["0.9"], "top_features": gi.head(5)[["label", "group", "mean_abs_phi"]].to_dict("records")},
        "8_policy": {"repeat_lift_pct": sim["repeat_lift_pct"], "blanket_lift_pct": sim["blanket_repeat_lift_pct"],
                     "net_cm_policy": sim["net_cm_policy"], "net_cm_blanket": sim["net_cm_blanket"], "subsidy_saved": sim["subsidy_saved"],
                     "guardrail_share": sim["guardrail_share"], "ab_n_per_arm": sim["ab_n_per_arm_at_policy_lift"],
                     "action_share": {a_: float(ba.loc[a_, "share"]) for a_ in ba.index}},
        "9_llm": {"source_counts": {s_: sum(e["s9_llm"]["source"] == s_ for e in examples) for s_ in ("llm", "template")},
                  "diagnostic_source": diag["source"]},
    }
    overall = {"roc_auc": rep["roc_auc"], "pr_auc": rep["pr_auc"], "base_rate": rep["base_rate"], "brier": rep["brier"], "ece": rep["ece"],
               "top_decile_lift": rep["top_decile_lift"], "top3_capture": rep["top3_capture"],
               "roc_auc_ecommerce": rep["by_domain"]["ecommerce"]["roc_auc"], "roc_auc_hospitality": rep["by_domain"]["hospitality"]["roc_auc"],
               "policy_repeat_lift_pct": sim["repeat_lift_pct"], "net_cm_policy": sim["net_cm_policy"],
               "net_cm_vs_blanket": sim["net_cm_policy"] - sim["net_cm_blanket"], "subsidy_saved": sim["subsidy_saved"],
               "runtime_s": round(time.time() - t_start, 1), "gpu": gpu.get("device")}
    jdump({"stages": stages, "overall": overall, "examples": examples}, METRICS / "flow_report.json")

    # artifacts + plots -------------------------------------------------------------------
    torch.save(markov.state_dict(), MODELS / "markov.pt")
    torch.save({"state": encoder.state_dict(), "vocab_size": V, "max_len": L,
                "arch": {"d_model": seq_cfg["d_model"], "n_heads": seq_cfg["n_heads"],
                         "n_layers": seq_cfg["n_layers"], "dropout": seq_cfg["dropout"]}}, MODELS / "sasrec.pt")
    scorer.save(MODELS)
    manifest = {"version": datetime.now().strftime("%Y%m%d-%H%M%S"), "backend": scorer.backend,
                "calibration": scorer.calibration, "n_customers": int(n), "n_features": len(scorer.features),
                "gpu": gpu, "created": datetime.now().isoformat(timespec="seconds"), "runtime_s": round(time.time() - t_start, 1)}
    jdump(manifest, MODELS / "manifest.json")
    jdump(rep, METRICS / "evaluation_report.json")
    _plots(yte, p, p_raw, cb, dl, scorer, Xte, phi, ex, pd.DataFrame(grid))
    log.info(f"done in {time.time() - t_start:.1f}s | PR-AUC {rep['pr_auc']:.3f} ROC-AUC {rep['roc_auc']:.3f} "
             f"ECE {rep['ece']:.4f} | policy lift {sim['repeat_lift_pct']:.1f}% net CM {sim['net_cm_policy']:,.0f}")
    return {"report": rep, "policy": sim, "manifest": manifest, "audit": audit}


def _plots(y, p, p_raw, cb, dl, scorer, Xte, phi, ex, grid):
    import shap
    fig, ax = plt.subplots(figsize=(5, 5))
    cb0 = M.calibration_bins(y, p_raw)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(cb0["conf"], cb0["acc"], "o-", label=f"raw (ECE {M.ece(y, p_raw):.3f})")
    ax.plot(cb["conf"], cb["acc"], "s-", label=f"calibrated (ECE {M.ece(y, p):.3f})")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed repeat rate")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.savefig(PLOTS / "calibration_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    pr, rc, _ = precision_recall_curve(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    axs[0].plot(rc, pr)
    axs[0].set(xlabel="Recall", ylabel="Precision", title=f"PR (AP {M.summarize(y, p)['pr_auc']:.3f})")
    axs[1].plot(fpr, tpr)
    axs[1].plot([0, 1], [0, 1], "k--", lw=1)
    axs[1].set(xlabel="FPR", ylabel="TPR", title=f"ROC (AUC {roc_auc_score(y, p):.3f})")
    fig.savefig(PLOTS / "pr_roc_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    sub = np.random.default_rng(0).choice(len(Xte), min(3000, len(Xte)), replace=False)
    plt.figure()
    shap.summary_plot(phi[sub], Xte.iloc[sub], feature_names=ex.label, show=False, max_display=15)
    plt.savefig(PLOTS / "shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()
    pv = grid.pivot_table(index="friction_high", columns="p_high", values="net_cm")
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pv.values, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pv.columns)), [f"{c:.2f}" for c in pv.columns])
    ax.set_yticks(range(len(pv.index)), [f"{c:.2f}" for c in pv.index])
    ax.set(xlabel="p_high threshold", ylabel="friction_high threshold", title="Policy net contribution margin")
    fig.colorbar(im)
    fig.savefig(PLOTS / "policy_roi_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-customers", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="small/fast run for smoke tests")
    ap.add_argument("--backend", choices=["xgboost", "lightgbm"], default=None)
    a = ap.parse_args()
    run(a.n_customers, a.quick, a.backend)
