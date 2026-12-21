"""Tabular + friction features from the observation window only.

$\\mathbf x_i^{tab}$: basket/category breadth, margin, 48h app adoption, browsing depth;
$\\mathbf x_i^{friction}$: SLA delta (delivery/check-in), lateness, issue/support contacts.
Each column carries a group tag in `FEATURE_META` used by the SHAP friction index
$\\Phi_i^{friction}=\\sum_{j\\in\\mathcal F}\\max(0,-\\phi_{i,j})$.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import AFFINITY_TOKENS, FRICTION_TOKENS

SLA_SCALE = {"ecommerce": 24.0, "hospitality": 0.75}
BROWSE_TOKENS = ["search", "view_product", "browse_home", "browse_new_category", "view_amenities", "browse_spa_dining"]

# name -> (group, human label)
FEATURE_META: dict[str, tuple[str, str]] = {
    "is_hospitality": ("neutral", "Hospitality booking"),
    "order_value": ("neutral", "First-order value"),
    "n_items": ("neutral", "Items in first order"),
    "category_breadth": ("affinity", "Category breadth"),
    "discount_frac": ("neutral", "Discount depth on first order"),
    "margin_pct": ("neutral", "Margin %"),
    "pltv_est": ("neutral", "Estimated pLTV"),
    "ch_paid": ("neutral", "Paid acquisition"),
    "ch_referral": ("affinity", "Referral acquisition"),
    "app_installed_48h": ("affinity", "App installed within 48h"),
    "app_install_hour_obs": ("affinity", "App install timing"),
    "n_events_48h": ("affinity", "Post-purchase activity volume"),
    "n_unique_actions": ("affinity", "Action diversity"),
    "browse_depth": ("affinity", "Post-purchase browsing depth"),
    "n_affinity_events": ("affinity", "Affinity actions (cart/wishlist/loyalty...)"),
    "hours_to_first_event": ("neutral", "Time to first post-purchase action"),
    "sla_delta_hours": ("friction", "Delivery/check-in delay vs promise"),
    "sla_ratio": ("friction", "Actual/promised ratio"),
    "sla_delta_z": ("friction", "Delay (normalised)"),
    "late_flag": ("friction", "Late vs SLA"),
    "issue_reported": ("friction", "Issue reported"),
    "support_contacts_48h": ("friction", "Support contacts in 48h"),
    "tracking_events_48h": ("friction", "Order tracking / returns lookups"),
    "markov_ll1": ("neutral", "Sequence typicality (1st-order Markov)"),
    "markov_ll2": ("neutral", "Sequence typicality (2nd-order Markov)"),
}
SEQ_DIM = 32
for _k in range(SEQ_DIM):
    FEATURE_META[f"z_seq_{_k}"] = ("affinity", f"Behavioural embedding dim {_k}")

TAB_COLS = [c for c, (g, _) in FEATURE_META.items() if not c.startswith("z_seq") and not c.startswith("markov")]


def build_tabular(customers: pd.DataFrame, first_orders: pd.DataFrame, friction: pd.DataFrame,
                  events_obs: pd.DataFrame) -> pd.DataFrame:
    """One row per customer (index=customer_id). Inputs must already be cut to the observation window."""
    c = customers.set_index("customer_id")
    fo = first_orders.set_index("customer_id")
    fr = friction.set_index("customer_id")
    X = pd.DataFrame(index=c.index)
    X["is_hospitality"] = (c["domain"] == "hospitality").astype(int)
    X["order_value"] = fo["order_value"]
    X["n_items"] = fo["n_items"]
    X["category_breadth"] = fo["category_breadth"]
    X["discount_frac"] = fo["discount_frac"]
    X["margin_pct"] = c["margin_pct"]
    X["pltv_est"] = c["pltv_est"]
    X["ch_paid"] = (c["channel"] == "paid").astype(int)
    X["ch_referral"] = (c["channel"] == "referral").astype(int)
    X["app_installed_48h"] = c["app_install_hour"].notna().astype(int)
    X["app_install_hour_obs"] = c["app_install_hour"]

    ev = events_obs
    g = ev.groupby("customer_id")
    X["n_events_48h"] = g.size().reindex(X.index).fillna(0)
    X["n_unique_actions"] = g["action"].nunique().reindex(X.index).fillna(0)
    X["hours_to_first_event"] = g["hours_since_t0"].min().reindex(X.index).fillna(48.0)

    def cnt(tokens):
        return ev[ev["action"].isin(tokens)].groupby("customer_id").size().reindex(X.index).fillna(0)

    X["browse_depth"] = cnt(BROWSE_TOKENS)
    X["n_affinity_events"] = cnt(AFFINITY_TOKENS)
    X["support_contacts_48h"] = cnt(["contact_support", "contact_front_desk"])
    X["tracking_events_48h"] = cnt(["track_delivery", "view_returns"])

    scale = c["domain"].map(SLA_SCALE)
    X["sla_delta_hours"] = fr["sla_delta_hours"]
    X["sla_ratio"] = fr["actual_hours"] / fr["promised_hours"].clip(lower=1e-3)
    X["sla_delta_z"] = (fr["sla_delta_hours"] / scale).clip(-2, 6)
    X["late_flag"] = (fr["sla_delta_hours"] > 0.1 * scale).astype(int)
    X["issue_reported"] = fr["issue_reported"]
    return X[TAB_COLS]
