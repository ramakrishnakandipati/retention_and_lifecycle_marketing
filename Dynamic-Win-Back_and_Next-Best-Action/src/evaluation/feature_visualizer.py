"""Exploratory, context-action and guardrail diagnostics + TreeSHAP attribution -> ``outputs/feature_visualizations/``."""
from __future__ import annotations

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.action_space import get_registry  # noqa: E402
from src.data.feature_engineering import CI, X_NAMES, build_x, xz_arms  # noqa: E402
from src.evaluation.plots import GRID, INK, MUTED, _save, style  # noqa: E402
from src.guardrails.action_masking import REASON_NAMES  # noqa: E402
from src.pipeline.policies import NeuralTSPolicy  # noqa: E402
from src.utils.gpu_utils import get_device  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET, YELLOW = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600"


def plot_dormancy_seasonality(b: Any) -> None:
    style()
    d, hid = b.data, b.hid
    first = d["day"] == 0
    ctx = d["ctx"][first]; hosp = hid["industry"][d["user"][first]] > 0
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for m, lab, c in ((~hosp, "E-commerce", BLUE), (hosp, "Hospitality", ORANGE)):
        axs[0].hist(ctx[m, CI["days_dormant"]].numpy(), bins=40, alpha=0.65, color=c, label=lab)
        axs[1].hist(ctx[m, CI["seasonality_delta_days"]].numpy(), bins=40, alpha=0.65, color=c, label=lab)
    axs[0].set(xlabel="Days dormant (9+ months = 270+)", ylabel="Customers", title="Dormancy distribution"); axs[0].legend()
    axs[1].set(xlabel="Days to seasonal booking / buying peak (negative = past)", title="Seasonal window delta"); axs[1].legend()
    touch = d["arm"] != 0
    s = ctx_all = d["ctx"][:, CI["seasonality_delta_days"]]
    bins = np.linspace(-90, 120, 15); idx = np.digitize(s.numpy(), bins)
    conv = d["conv"].numpy(); t = touch.numpy()
    rate = [conv[(idx == i) & t].mean() * 100 if ((idx == i) & t).sum() > 50 else np.nan for i in range(1, len(bins))]
    axs[2].plot((bins[:-1] + bins[1:]) / 2, rate, color=VIOLET, lw=2, marker="o", ms=5)
    axs[2].set(xlabel="Days to seasonal peak", ylabel="Conversion rate per touch (%)", title="Conversion peaks near the seasonal window")
    _save(fig, "feature_visualizations", "dormancy_seasonality_dist.png", "dormant days and seasonal window delta distributions")


def plot_fatigue(b: Any) -> None:
    style()
    d = b.data
    reg = get_registry()
    touch = d["arm"] != 0
    ch = torch.as_tensor(reg.channel_idx)[d["arm"]]
    click = d["click"].numpy()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for col, ax, xl in (("touches_last_7d", axs[0], "Touches in the last 7 days"), ("unopened_streak", axs[1], "Consecutive unopened touches")):
        v = d["ctx"][:, CI[col]].numpy().astype(int)
        for ci, (cn, c) in enumerate(zip(reg.channels, (BLUE, ORANGE, AQUA))):
            xs, ys = [], []
            for k in range(0, 7):
                m = touch.numpy() & (ch.numpy() == ci) & (v == k)
                if m.sum() > 200:
                    xs.append(k); ys.append(click[m].mean() * 100)
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=5, label=cn)
        ax.set(xlabel=xl, ylabel="Click / engagement rate (%)"); ax.legend(title="channel", fontsize=9)
    axs[0].set_title("Engagement decay vs. rolling 7-day touches"); axs[1].set_title("Engagement decay vs. unopened streak")
    _save(fig, "feature_visualizations", "channel_fatigue_decay.png", "engagement decay vs rolling touches and unopened streaks")


@torch.no_grad()
def plot_arm_heatmap(b: Any) -> None:
    style()
    dev, reg, sim = get_device(), get_registry(), b.sim
    te = b.subset(2)
    ctx = te["ctx"][te["day"] == 0][:8000].to(dev)
    allowed, _ = sim.masker.mask(ctx)
    pol = NeuralTSPolicy(b.neu, 8, 0.0)
    arm = torch.cat([pol.act(ctx[i:i + 4000], allowed[i:i + 4000]) for i in range(0, ctx.shape[0], 4000)])
    c = lambda k: ctx[:, CI[k]]  # noqa: E731
    segs = {"High LTV (top 25%)": c("historical_ltv") >= c("historical_ltv").quantile(0.75),
            "Low LTV (bottom 25%)": c("historical_ltv") <= c("historical_ltv").quantile(0.25),
            "Near seasonal peak (|d|<20)": c("seasonality_delta_days").abs() < 20,
            "Far from peak (|d|>60)": c("seasonality_delta_days").abs() > 60,
            "Long dormant (>450d)": c("days_dormant") > 450, "Recently touched (>=2/7d)": c("touches_last_7d") >= 2,
            "Unopened streak >=3": c("unopened_streak") >= 3, "Thin margin (<30%)": c("gross_margin_rate") < 0.30}
    cols = ["Holdout"] + [f"{ch}|{o}" for ch in reg.channels for o in reg.offers]
    col_of = torch.zeros(reg.n_arms, dtype=torch.long)
    for a in reg.arms[1:]:
        col_of[a.arm_id] = 1 + reg.channels.index(a.channel) * len(reg.offers) + reg.offers.index(a.offer)
    col = col_of.to(dev)[arm]
    M = np.zeros((len(segs), len(cols)))
    for i, m in enumerate(segs.values()):
        cnt = torch.bincount(col[m], minlength=len(cols)).float()
        M[i] = (cnt / cnt.sum().clamp(min=1)).cpu().numpy() * 100
    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(M, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(segs))); ax.set_yticklabels(list(segs), fontsize=9); ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 4:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > M.max() * 0.55 else INK)
    fig.colorbar(im, ax=ax, label="% of segment allocated"); ax.set_title("Neural-TS arm allocation: channel x offer tier by customer segment")
    _save(fig, "feature_visualizations", "arm_selection_heatmap.png", "selected (channel x offer tier) allocation across segments")


def plot_guardrail_funnel(audit: dict[str, Any]) -> None:
    style()
    f = audit["funnel"]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    names = ["opt_in", "frequency_cap", "quiet_hours", "margin_floor", "fatigue_streak"]
    pretty = ["Channel opt-in", "Frequency cap", "Quiet hours / send window", "Margin floor", "Fatigue streak"]
    vals = [f["rule_trigger_rate"][n] * 100 for n in names]
    order = np.argsort(vals)
    axs[0].barh(np.array(pretty)[order], np.array(vals)[order], color=BLUE, height=0.55)
    for i, v in enumerate(np.array(vals)[order]):
        axs[0].text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    axs[0].set(xlabel="% of (context, touch-arm) pairs rejected by rule", title="Arm rejection breakdown by guardrail"); axs[0].set_xlim(0, max(vals) * 1.15)
    tot = 180.0; allowed = f["mean_allowed_touch_arms"]
    axs[1].bar(["Touch arms\n(180)", "Allowed after\nmasking"], [tot, allowed], color=[GRID, AQUA], width=0.5)
    axs[1].text(0, tot + 3, "180", ha="center"); axs[1].text(1, allowed + 3, f"{allowed:.0f} avg", ha="center")
    axs[1].set(ylabel="Arms per decision", title=f"Masking funnel (holdout-only in {f['holdout_only_rate'] * 100:.0f}% of contexts)")
    _save(fig, "feature_visualizations", "guardrail_masking_funnel.png", "arm rejection breakdown by guardrail")


def plot_shap(b: Any) -> None:
    import shap
    style()
    dev, reg = get_device(), get_registry()
    tr = b.subset(0)
    n = 6000
    x = build_x(tr["ctx"][:n].to(dev)); arm = tr["arm"][:n].to(dev)
    xz = xz_arms(x, arm).cpu().numpy()
    names = X_NAMES + [f"z_ch_{c}" for c in reg.channels] + [f"z_offer_{o}" for o in reg.offers] + \
        [f"z_theme_{t}" for t in reg.themes] + [f"z_win_{w}" for w in reg.windows] + ["z_holdout"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    for ax, mdl, title, c in ((axs[0], b.xgb.reward, "Net reward model (GPU XGBoost TreeSHAP)", BLUE),
                              (axs[1], b.xgb.optout, "Opt-out risk model (GPU XGBoost TreeSHAP)", ORANGE)):
        sv = shap.TreeExplainer(mdl.get_booster()).shap_values(xz)
        imp = np.abs(sv).mean(0); top = np.argsort(imp)[-14:]
        ax.barh(np.array(names)[top], imp[top], color=c, height=0.6)
        ax.set(xlabel="mean |SHAP|", title=title)
    _save(fig, "feature_visualizations", "feature_importance_shap.png", "GPU XGBoost TreeSHAP attribution for reward and opt-out")


def make_all_feature_plots(b: Any, res: dict[str, Any]) -> None:
    plot_dormancy_seasonality(b); plot_fatigue(b); plot_arm_heatmap(b); plot_guardrail_funnel(res["audit"]); plot_shap(b)
