"""End-to-end flow report: per-stage metrics + worked customer examples (2 per domain).

Each stage maps to a math block: cutoff $\\mathcal W_{obs}=[T_0,T_0+48h]$, Markov $\\mathcal L_{Markov}$, SASRec $\\mathbf z^{seq}$,
GBDT $\\hat p=\\sigma(af+b)$, TreeSHAP $\\Phi^{friction}=\\sum\\max(0,-\\phi_j)$, policy $\\mathbb E[\\Delta CM(a)]$.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SHOW_FEATURES = ["order_value", "category_breadth", "discount_frac", "app_installed_48h", "n_events_48h", "browse_depth",
                 "sla_delta_hours", "late_flag", "issue_reported", "support_contacts_48h", "markov_ll1"]


def pick_examples(domain_arr, p, fi, seed: int = 0) -> list[dict]:
    """Per domain: one at-risk (low p, high friction) and one habit-prone (high p, low friction) test customer."""
    out = []
    for dom in ("ecommerce", "hospitality"):
        idx = np.where(domain_arr == dom)[0]
        lo_p = idx[p[idx] <= np.median(p[idx])]
        hi_p = idx[p[idx] > np.median(p[idx])]
        risk = lo_p[np.argsort(fi[lo_p])][int(len(lo_p) * 0.97)]          # ~97th pct friction among low-p
        habit = hi_p[np.argsort(-(p[hi_p] - fi[hi_p]))][int(len(hi_p) * 0.02)]   # top ~2% high p / low friction
        out += [{"domain": dom, "kind": "at_risk", "pos": int(risk)}, {"domain": dom, "kind": "habit_prone", "pos": int(habit)}]
    return out


def build_trace(ex_def, *, data, obs, X, Xte, te_ids, p, p_raw, phi, fi, ai, scorer, explainer, engine, llm, markov_mean, obs_h):
    i, cid = ex_def["pos"], int(te_ids[ex_def["pos"]])
    cust = data["customers"].set_index("customer_id").loc[cid]
    fo = data["orders"][(data["orders"]["customer_id"] == cid)]
    first = fo[fo["order_idx"] == 1].iloc[0]
    later = fo[fo["order_idx"] > 1]
    ev_all = data["events"][data["events"]["customer_id"] == cid].sort_values("hours_since_t0")
    ev_obs = ev_all[ev_all["hours_since_t0"] <= obs_h]
    fr = data["friction"].set_index("customer_id").loc[cid]
    t0 = cust["t0"]
    later = later.assign(day=(later["order_ts"] - t0).dt.total_seconds() / 86400.0)
    in_target = later[(later["day"] * 24 > obs_h) & (later["day"] <= 60)]
    row = Xte.iloc[[i]]
    dec = engine.decide([p[i]], [fi[i]], [row["margin_pct"].iloc[0]], [row["pltv_est"].iloc[0]]).iloc[0]
    drv = explainer.drivers(Xte, phi, i, 3)
    pos = [d["label"] for d in drv["positive"]]
    neg = [d["label"] for d in drv["negative"]]
    msg = llm.personalized_message(ex_def["domain"], dec["action"], pos, neg, float(p[i]), "Alex")
    z = row[[c for c in row.columns if c.startswith("z_seq_")]].values[0]
    unit = "h late vs promise" if ex_def["domain"] == "ecommerce" else "h check-in wait over SLA"
    return {
        "id": f"{ex_def['domain']}_{ex_def['kind']}", "customer_id": cid, "domain": ex_def["domain"], "kind": ex_def["kind"],
        "s1_data": {
            "first_order": {"value": float(first["order_value"]), "items": int(first["n_items"]), "categories": int(first["category_breadth"]),
                            "discount": float(first["discount_frac"]), "channel": cust["channel"], "margin_pct": float(cust["margin_pct"]),
                            "pltv_est": float(cust["pltv_est"])},
            "friction": {"promised_h": float(fr["promised_hours"]), "actual_h": float(fr["actual_hours"]),
                         "delta_h": float(fr["sla_delta_hours"]), "unit": unit, "issue_reported": int(fr["issue_reported"])},
            "raw_events_7d": int(len(ev_all)),
        },
        "s2_cutoff": {
            "events_kept": int(len(ev_obs)), "events_dropped": int(len(ev_all) - len(ev_obs)),
            "max_kept_hour": float(ev_obs["hours_since_t0"].max()) if len(ev_obs) else 0.0,
            "app_install_hour_raw": None if pd.isna(cust["app_install_hour"]) else float(cust["app_install_hour"]),
            "app_install_visible": bool(not pd.isna(cust["app_install_hour"]) and cust["app_install_hour"] <= obs_h),
            "actual_later_orders_days": [round(float(d), 1) for d in later["day"]],
            "target_y": int(len(in_target) > 0),
        },
        "s3_features": {k: (None if pd.isna(row[k].iloc[0]) else round(float(row[k].iloc[0]), 3)) for k in SHOW_FEATURES},
        "s4_markov": {"ll1": float(row["markov_ll1"].iloc[0]), "ll2": float(row["markov_ll2"].iloc[0]), "train_mean_ll1": markov_mean,
                      "sequence": [f"{a}@{h:.0f}h" for a, h in zip(ev_obs["action"].head(10), ev_obs["hours_since_t0"].head(10))]},
        "s5_sasrec": {"z_norm": float(np.linalg.norm(z)), "z_head": [round(float(v), 2) for v in z[:6]]},
        "s6_score": {"margin": float(scorer.margin(row)[0]), "p_raw": float(p_raw[i]), "p_calibrated": float(p[i])},
        "s7_shap": {"friction_index": float(fi[i]), "affinity_index": float(ai[i]), "positive": drv["positive"], "negative": drv["negative"]},
        "s8_policy": {"quadrant": dec["quadrant"], "planned_action": dec["planned_action"], "action": dec["action"],
                      "guardrail_applied": bool(dec["guardrail_applied"]), "expected_dcm": float(dec["expected_dcm"]),
                      "p_action": float(dec["p_action"])},
        "s9_llm": msg,
    }
