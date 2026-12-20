"""Publication-grade (300 DPI) evaluation figures -> outputs/plots/.

Reads the artifacts produced by ``src.models.trainer`` (``model_comparison.json``,
``rct_test_predictions.parquet``) so figures always match the reported metrics.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.feature_engineering import load_modeling_frame
from src.evaluation import uplift_metrics as um
from src.utils.config import load_config, output_dir
from src.utils.logger import get_logger

log = get_logger("visualizer")
PALETTE = {"DragonNet": "#2a6fdb", "TARNet": "#7a5cc7", "X-Learner": "#e08a1e", "DR-Learner": "#2a9d6f", "CausalForestDML": "#c8413b"}
QUAD_COLORS = {"Persuadable": "#2a9d6f", "Sure Thing": "#e0a81e", "Lost Cause": "#8c96a3", "Sleeping Dog": "#c8413b"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})


def _save(fig, name: str):
    p = output_dir("plots") / name
    fig.tight_layout()
    fig.savefig(p, dpi=300)
    plt.close(fig)
    return p


def load_eval_frame() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = load_modeling_frame()
    te = df[df.split == "rct_test"].reset_index(drop=True)
    preds = pd.read_parquet(output_dir("data") / "rct_test_predictions.parquet")
    metrics = json.loads((output_dir("metrics") / "model_comparison.json").read_text())
    return te, preds, metrics


def plot_qini_uplift(te, preds, models):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m in models:
        c = um.uplift_curves(preds[f"{m}__tau_margin"].values, te.net_margin.values, te.treatment.values)
        axes[0].plot(c["fraction"], c["qini"], label=m, color=PALETTE.get(m), lw=2)
        axes[1].plot(c["fraction"], c["uplift"], label=m, color=PALETTE.get(m), lw=2)
    axes[0].plot(c["fraction"], c["random_qini"], "k--", label="Random", lw=1)
    axes[1].plot(c["fraction"], c["random_uplift"], "k--", label="Random", lw=1)
    axes[0].set(title="Qini curve - net contribution margin (RCT test)", xlabel="Fraction targeted (ranked by tau_margin)", ylabel="Cumulative incremental margin ($)")
    axes[1].set(title="Cumulative uplift (gain) curve", xlabel="Fraction targeted", ylabel="Uplift x fraction ($)")
    axes[0].legend(frameon=False)
    return _save(fig, "qini_and_uplift_curves.png")


def plot_deciles(te, preds, best):
    tab = um.decile_table(preds[f"{best}__tau_margin"].values, te.net_margin.values, te.treatment.values)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = tab["decile"].values
    ax.bar(x - .2, tab["pred_tau"], .4, label="Predicted tau_margin", color="#2a6fdb")
    ax.bar(x + .2, tab["obs_uplift"], .4, yerr=1.96 * tab["obs_se"], label="Observed RCT uplift (95% CI)", color="#e08a1e", capsize=3)
    ax.axhline(0, color="k", lw=.8)
    ax.set(title=f"Uplift-by-decile calibration - {best}", xlabel="Decile (1 = highest predicted net lift)", ylabel="Net margin lift per customer ($)", xticks=x)
    ax.legend(frameon=False)
    tab.to_csv(output_dir("metrics") / "decile_calibration.csv", index=False)
    return _save(fig, "decile_calibration.png")


def plot_policies(metrics, best):
    pol = pd.DataFrame(metrics["models"][best]["test"]["policies"])
    pol = pol[pol.policy != "No Offer"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    cols = ["#8c96a3", "#e0a81e", "#e08a1e", "#2a9d6f"]
    short = ["Blanket 20%", "Churn-risk", "Naive uplift", "Margin-aware pi*"]
    err = np.vstack([pol.dr_lift_per_customer - pol.lift_ci_lo, pol.lift_ci_hi - pol.dr_lift_per_customer])
    axes[0].bar(short, pol.dr_lift_per_customer, yerr=err, color=cols, capsize=4)
    axes[0].axhline(0, color="k", lw=.8)
    axes[0].set(title="DR-OPE incremental net margin vs no offer ($/customer, 95% bootstrap CI)", ylabel="$ per customer")
    axes[1].bar(short, pol.cannibalized_margin / 1e3, color=cols)
    axes[1].set(title="Margin given away to baseline renewers (cannibalization, $k)", ylabel="$ thousand")
    for a in axes:
        a.tick_params(axis="x", rotation=15)
    return _save(fig, "policy_comparison.png")


def plot_model_benchmark(metrics):
    ms = metrics["models"]
    names = list(ms)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].bar(names, [ms[n]["train_seconds"] for n in names], color=[PALETTE.get(n) for n in names])
    axes[0].set(title=f"Training time (s) on {metrics['cuda'].get('device', 'cpu')}", ylabel="seconds")
    axes[1].bar(names, [ms[n]["test"]["qini_margin"] for n in names], color=[PALETTE.get(n) for n in names])
    axes[1].set(title="Qini coefficient - net margin (RCT test)", ylabel="$")
    axes[2].bar(names, [ms[n]["test"]["tau_r_corr_truth"] for n in names], color=[PALETTE.get(n) for n in names])
    axes[2].set(title="Corr(tau_R estimate, ground truth)", ylim=(0.7, 1.0))
    for a in axes:
        a.tick_params(axis="x", rotation=25)
    return _save(fig, "model_benchmark.png")


def plot_quadrants(te, preds, best):
    from src.policy.guardrails import GuardrailConfig, apply_guardrails
    cfg = load_config()
    g = GuardrailConfig.from_config(cfg)
    dec = apply_guardrails(te.customer_id, preds[f"{best}__tau"], preds[f"{best}__tau_std"],
                           np.clip(pd.read_parquet(output_dir("data") / "scores_best.parquet").set_index("customer_id").loc[te.customer_id, "p0"], .001, .999),
                           te.margin_per_renewal, te.gross_basket_revenue, cfg["economics"]["default_discount"], g)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for q, c in QUAD_COLORS.items():
        d = dec[dec.quadrant == q]
        axes[0].scatter(d.p0, d.tau_r, s=5, alpha=.45, color=c, label=f"{q} ({len(d)})")
        axes[1].scatter(d.tau_r, d.tau_margin, s=5, alpha=.45, color=c)
    axes[0].axhline(g.persuadable_tau_r, color="k", ls=":", lw=1)
    axes[0].axhline(g.sleeping_dog_tau_r, color="k", ls=":", lw=1)
    axes[0].axvline(g.sure_thing_p0, color="k", ls=":", lw=1)
    axes[0].set(xlabel="Baseline renewal P(R=1|T=0,x)", ylabel="Renewal uplift tau_R(x)", title="Quadrant segmentation")
    axes[0].legend(frameon=False, markerscale=3)
    axes[1].axhline(0, color="k", lw=.8)
    axes[1].set(xlabel="Renewal uplift tau_R(x)", ylabel="Net margin lift tau_margin(x) ($)", title="Net margin lift vs renewal uplift")
    return _save(fig, "quadrant_segmentation.png")


def plot_training_curve(metrics):
    h = pd.DataFrame(metrics["history_dragonnet"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(h.epoch, h.train_loss, label="train", lw=2)
    ax.plot(h.epoch, h.val_loss, label="validation (observational)", lw=2)
    ax.set(title="DragonNet loss (ensemble member 1, bf16 AMP)", xlabel="epoch", ylabel="loss")
    ax.legend(frameon=False)
    return _save(fig, "dragonnet_training_curve.png")


def generate_all() -> list[str]:
    te, preds, metrics = load_eval_frame()
    best = metrics["best_model"]
    models = list(metrics["models"])
    paths = [plot_qini_uplift(te, preds, models), plot_deciles(te, preds, best), plot_policies(metrics, best),
             plot_model_benchmark(metrics), plot_quadrants(te, preds, best), plot_training_curve(metrics)]
    log.info("plots_written", extra={"ctx": {"files": [p.name for p in paths]}})
    return [str(p) for p in paths]


if __name__ == "__main__":
    print("\n".join(generate_all()))
