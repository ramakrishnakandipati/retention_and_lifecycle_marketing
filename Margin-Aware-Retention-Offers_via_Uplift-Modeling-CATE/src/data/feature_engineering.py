"""Derive the 10 model features (+ economics columns) from raw behavioural logs.

Only *observable* columns are used. Ground truth is never touched here.
Run as a script to also write distribution / correlation plots to
``outputs/feature_viz/``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import load_config, output_dir
from src.utils.logger import get_logger

log = get_logger("data.features")

FEATURES = [
    "price_elasticity_idx",
    "discount_sensitivity_ratio",
    "trailing_12m_gross_margin_pct",
    "avg_basket_gross_revenue",
    "return_rate",
    "ipt_acceleration_ratio",
    "days_since_last_order",
    "campaign_open_velocity",
    "unsubscribe_risk_score",
    "loyalty_points_to_threshold_ratio",
]
CATEGORICAL = ["favorite_category", "loyalty_tier"]
ECON = ["margin_per_renewal", "gross_basket_revenue"]
META = ["customer_id", "treatment", "renewed", "net_margin", "is_rct", "split", "applied_discount"]


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(index=raw.index)
    df["customer_id"] = raw["customer_id"]
    # promo response: % volume change per % price cut (>0 = deal responsive)
    df["price_elasticity_idx"] = raw["promo_qty_change_pct"] / (-raw["promo_price_change_pct"]).clip(lower=1e-3)
    df["discount_sensitivity_ratio"] = raw["discounted_orders_12m"] / raw["orders_12m"].clip(lower=1)
    df["trailing_12m_gross_margin_pct"] = (raw["revenue_12m"] - raw["cogs_12m"]) / raw["revenue_12m"].clip(lower=1e-6)
    df["avg_basket_gross_revenue"] = raw["revenue_12m"] / raw["orders_12m"].clip(lower=1)
    df["return_rate"] = raw["returned_units_12m"] / raw["units_12m"].clip(lower=1)
    # >1: buying faster recently than historically
    df["ipt_acceleration_ratio"] = raw["mean_ipt_days_hist"] / raw["mean_ipt_days_recent"].clip(lower=1e-3)
    df["days_since_last_order"] = raw["days_since_last_order"]
    df["campaign_open_velocity"] = raw["emails_opened_8w"] / 8.0               # opens / week
    fatigue = (raw["unsub_page_visits_90d"] + 3 * raw["spam_complaints_90d"]) / 4.0
    df["unsubscribe_risk_score"] = 1.0 - np.exp(-fatigue)                       # saturating 0..1
    df["loyalty_points_to_threshold_ratio"] = raw["loyalty_points_balance"] / raw["loyalty_points_next_tier"].clip(lower=1)
    for c in CATEGORICAL:
        df[c] = raw[c]
    df["gross_basket_revenue"] = df["avg_basket_gross_revenue"]
    df["margin_per_renewal"] = df["avg_basket_gross_revenue"] * df["trailing_12m_gross_margin_pct"]
    for c in META[1:]:
        df[c] = raw[c]
    return df


def load_modeling_frame() -> pd.DataFrame:
    p = output_dir("data") / "customers.parquet"
    if not p.exists():
        build()
    return pd.read_parquet(p)


def build() -> pd.DataFrame:
    raw = pd.read_parquet(output_dir("data") / "raw_customers.parquet")
    df = engineer(raw)
    df.to_parquet(output_dir("data") / "customers.parquet", index=False)
    log.info("features_built", extra={"ctx": {"rows": len(df), "features": FEATURES}})
    return df


def plot_feature_viz(df: pd.DataFrame) -> None:
    """EDA plots. Archetype colouring uses ground truth for *diagnostics only*."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    out = output_dir("feature_viz")
    gt_path = output_dir("data") / "ground_truth.parquet"
    d = df.copy()
    if gt_path.exists():
        d = d.merge(pd.read_parquet(gt_path)[["customer_id", "archetype"]], on="customer_id")
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    for ax, f in zip(axes.ravel(), FEATURES):
        if "archetype" in d:
            sns.kdeplot(data=d, x=f, hue="archetype", common_norm=False, fill=True, alpha=.25, ax=ax, legend=(f == FEATURES[0]))
        else:
            sns.histplot(d[f], ax=ax)
        ax.set_title(f, fontsize=9)
    fig.suptitle("Feature distributions by behavioural archetype (diagnostic view)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "feature_distributions.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(d[FEATURES].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature correlation matrix")
    fig.tight_layout()
    fig.savefig(out / "feature_correlation.png", dpi=200)
    plt.close(fig)

    # confounding diagnostic: treated vs control feature balance, observational vs RCT
    rows = []
    for name, sub in (("observational", d[d.is_rct == 0]), ("RCT", d[d.is_rct == 1])):
        for f in FEATURES:
            a, b = sub.loc[sub.treatment == 1, f], sub.loc[sub.treatment == 0, f]
            rows.append((name, f, (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12)))
    bal = pd.DataFrame(rows, columns=["cohort", "feature", "smd"])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(data=bal, y="feature", x="smd", hue="cohort", ax=ax)
    ax.axvline(0, color="k", lw=.8)
    ax.set_title("Treated-vs-control standardized mean difference\n(confounded observational data vs balanced RCT)")
    fig.tight_layout()
    fig.savefig(out / "covariate_balance.png", dpi=200)
    plt.close(fig)
    bal.to_csv(out / "covariate_balance.csv", index=False)


def main() -> None:
    df = build()
    plot_feature_viz(df)
    print(df[FEATURES].describe().T[["mean", "std", "min", "max"]].round(3))


if __name__ == "__main__":
    main()
