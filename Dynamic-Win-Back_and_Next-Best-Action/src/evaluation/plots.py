"""Training, regret and OPE charts (300 DPI) written to ``outputs/plots/``.

Palette: validated categorical reference slots in fixed order, one colour per policy entity across every chart.
"""
from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.output_manager import get_output_manager  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
POLICY_COLORS: dict[str, str] = {
    "Batch-and-Blast": "#f47230", "Rule-Based Heuristic": "#f2a600", "Linear-TS (GPU)": "#257de0",
    "Neural-TS (GPU)": "#6a4ce2", "Offline CQL (GPU)": "#00b894", "Random (guardrailed)": "#999999",
    "No-Touch (Holdout only)": "#666666", "Myopic Oracle (upper bound)": "#008a17", "Logging policy (pi_0)": "#ee7fac",
    "Linear-TS (cold start)": "#257de0", "LinUCB (cold start)": "#00b894", "Neural-TS (warm backbone)": "#6a4ce2",
}
DPI = 300


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.size": 10,
        "axes.edgecolor": "#c9c9c9", "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    })


def _save(fig: plt.Figure, category: str, name: str, desc: str) -> None:
    om = get_output_manager()
    fig.savefig(om.path(category, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    om.register(category, name, desc)


def _hist() -> list[dict[str, Any]]:
    p = get_output_manager().path("metrics", "training_history.jsonl")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def plot_regret(regret: dict[str, Any]) -> None:
    style()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    rounds = regret["rounds"]
    ends = sorted(((ys[-1], name) for name, ys in regret["cum_regret"].items()), reverse=True)
    ypos, gap = {}, (max(e for e, _ in ends) - min(e for e, _ in ends)) * 0.06 + 1
    prev = None
    for val, name in ends:                                  # de-overlap end labels
        y = val if prev is None else min(val, prev - gap)
        ypos[name] = y
        prev = y
    for name, ys in regret["cum_regret"].items():
        c = POLICY_COLORS.get(name, "#999999")
        ax.plot(rounds, ys, color=c, lw=2, label=name)
        ax.annotate(f"{ys[-1]:,.0f}", (rounds[-1], ys[-1]), xytext=(rounds[-1] * 1.015, ypos[name]), textcoords="data", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Decisions (online rounds x batch)"); ax.set_ylabel("Cumulative net-margin regret vs. myopic oracle")
    ax.set_title("Cumulative regret: online and simulated, lower is better")
    ax.set_xlim(0, rounds[-1] * 1.08); ax.legend(loc="upper left", fontsize=9)
    _save(fig, "plots", "cumulative_regret_curves.png", "online cumulative net-margin regret vs policies")


def plot_neural_loss() -> None:
    style()
    h = [r for r in _hist() if r.get("model") == "neural_ts"]
    ep = [r["epoch"] for r in h]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    axs[0].plot(ep, [r["train_mse"] for r in h], color="#257de0", lw=2, label="train MSE")
    axs[0].plot(ep, [r["val_mse"] for r in h], color="#f47230", lw=2, label="validation MSE")
    axs[0].set(xlabel="Epoch", ylabel="MSE (scaled reward)", title="Neural-TS regression loss"); axs[0].legend()
    axs[1].plot(ep, [r["l2_norm"] for r in h], color="#6a4ce2", lw=2, label="sum of squared weights")
    axs[1].set(xlabel="Epoch", ylabel="L2 weight norm", title="L2 regularisation term"); axs[1].legend()
    _save(fig, "plots", "neural_ts_training_loss.png", "Neural-TS MSE and L2 train/val convergence")


def plot_cql_loss() -> None:
    style()
    h = [r for r in _hist() if r.get("model") == "cql"]
    ep = [r["epoch"] for r in h]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    axs[0].plot(ep, [r["train_bellman"] for r in h], color="#257de0", lw=2, label="train")
    axs[0].plot(ep, [r["val_bellman"] for r in h], color="#f47230", lw=2, label="validation")
    axs[0].set(xlabel="Epoch", ylabel="Bellman error", title="Bellman (TD) error"); axs[0].legend()
    axs[1].plot(ep, [r["train_conservative"] for r in h], color="#257de0", lw=2, label="train")
    axs[1].plot(ep, [r["val_conservative"] for r in h], color="#f47230", lw=2, label="validation")
    axs[1].set(xlabel="Epoch", ylabel="logsumexp Q - Q(s,a_data)", title="CQL conservative penalty"); axs[1].legend()
    axs[2].plot(ep, [r["q_mean"] for r in h], color="#00b894", lw=2, label="mean Q on logged actions")
    axs[2].set(xlabel="Epoch", ylabel="Q (scaled)", title="Q-value level"); axs[2].legend()
    _save(fig, "plots", "cql_bellman_conservative_loss.png", "CQL Bellman error vs conservative penalty")


def plot_ope(ope: dict[str, Any]) -> None:
    style()
    pol = ope["policies"]
    names = list(pol)
    ests = [("SNIPS", "#257de0"), ("DM", "#f47230"), ("DR", "#00b894")]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    h = 0.22
    for j, (e, c) in enumerate(ests):
        y = np.arange(len(names)) + (j - 1) * h
        v = np.array([pol[n][e]["estimate"] for n in names]); lo = np.array([pol[n][e]["ci_low"] for n in names]); hi = np.array([pol[n][e]["ci_high"] for n in names])
        ax.barh(y, v, height=h * 0.8, color=c, label=e, alpha=0.95)
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
    ax.scatter([pol[n]["true_value"] for n in names], np.arange(len(names)), marker="D", s=44, color="white", edgecolor=INK, zorder=5, label="simulator truth")
    ax.axvline(0, color="#c9c9c9", lw=1)
    ax.set_yticks(np.arange(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel("Expected net reward per decision (95% user-cluster bootstrap CI)")
    ax.set_title("Off-policy evaluation: SNIPS vs Direct Method vs Doubly Robust")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, "plots", "ope_policy_comparison_ci.png", "SNIPS, DM and DR policy value with 95% bootstrap CIs")


def plot_pareto(kpi: pd.DataFrame) -> None:
    style()
    k = kpi.set_index("policy")
    blast = k.loc["Batch-and-Blast"]
    fig, ax = plt.subplots(figsize=(9, 5.8))
    x0, x1 = 0.0, blast.optout_rate * 100 * 1.12
    ax.axvspan(x0, blast.optout_rate * 100 * 0.70, ymin=0, ymax=1, color="#008a17", alpha=0.07)
    ax.axvline(blast.optout_rate * 100 * 0.70, color="#008a17", ls="--", lw=1)
    ax.text(blast.optout_rate * 100 * 0.70, k.conversion_rate.min() * 100, " target: opt-out -30% vs. blast", color=INK, fontsize=8, va="bottom")
    for lift, ls in ((1.10, ":"), (1.20, "--")):
        ax.axhline(blast.conversion_rate * 100 * lift, color="#666666", ls=ls, lw=1)
        ax.text(x1, blast.conversion_rate * 100 * lift, f"+{round((lift - 1) * 100)}% conv. vs blast ", ha="right", va="bottom", fontsize=8, color=MUTED)
    for name, r in k.iterrows():
        c = POLICY_COLORS.get(name, "#999999")
        ax.scatter(r.optout_rate * 100, r.conversion_rate * 100, s=110, color=c, edgecolor="white", linewidth=1.5, zorder=4)
        off = {"Offline CQL (GPU)": (-10, -15), "Linear-TS (GPU)": (9, -14), "Rule-Based Heuristic": (9, -14)}.get(name, (8, 6))
        ax.annotate(name, (r.optout_rate * 100, r.conversion_rate * 100), xytext=off, textcoords="offset points", fontsize=8.5,
                    ha="right" if off[0] < 0 else "left")
    ax.set_xlim(-0.5, x1); ax.set_xlabel("Opt-out rate within 14 days (%), lower is better")
    ax.set_ylabel("Win-back conversion rate within 14 days (%), higher is better")
    ax.set_title("Conversion lift vs. opt-out reduction (closed-loop 14-day rollouts)")
    _save(fig, "plots", "uplift_vs_optout_pareto.png", "conversion lift vs opt-out reduction by policy")


def plot_calibration(calib: dict[str, Any]) -> None:
    style()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, pk, ok, title, lab, c in ((axs[0], "pred_conv", "obs_conv", "Conversion probability (XGBoost, held-out users)", "probability", "#257de0"),
                                       (axs[1], "pred_reward", "obs_reward", "Net reward (Neural-TS posterior mean, held-out)", "reward", "#6a4ce2")):
        p, o = calib[pk].numpy(), calib[ok].numpy()
        q = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
        b = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
        px = np.array([p[b == i].mean() for i in range(len(q) - 1)]); oy = np.array([o[b == i].mean() for i in range(len(q) - 1)])
        se = np.array([o[b == i].std() / max((b == i).sum(), 1) ** 0.5 for i in range(len(q) - 1)])
        lim = [min(px.min(), oy.min()), max(px.max(), oy.max())]
        ax.plot(lim, lim, color="#999999", ls="--", lw=1, label="perfect calibration")
        ax.errorbar(px, oy, yerr=1.96 * se, color=c, marker="o", lw=2, ms=6, capsize=2.5, label="decile bins (95% CI)")
        ax.set(xlabel=f"Predicted {lab}", ylabel=f"Observed mean {lab}", title=title); ax.legend(fontsize=9)
    _save(fig, "plots", "calibration_reliability.png", "predicted vs observed reward and conversion calibration")


def make_all_plots(res: dict[str, Any]) -> None:
    plot_regret(res["regret"]); plot_neural_loss(); plot_cql_loss(); plot_ope(res["ope"])
    plot_pareto(res["kpis"]); plot_calibration(res["ope"]["calib"])
