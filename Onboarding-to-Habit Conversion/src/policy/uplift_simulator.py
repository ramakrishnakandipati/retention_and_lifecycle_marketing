"""Offline policy evaluation.

No counterfactual exists in logged data, so per-action effects are *assumed* (config `policy.actions`).
Expected repeats under policy: $\\sum_i \\hat p_i(a_i)$ vs. no-program $\\sum_i\\hat p_i(0)$;
net CM $=\\sum_i \\mathbb E[\\Delta CM_i(a_i)]$. A/B sizing (per arm):
$$n=\\frac{2\\,(z_{1-\\alpha/2}+z_{1-\\beta})^2\\,\\bar p(1-\\bar p)}{(p_1-p_0)^2}$$
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.policy.activation_engine import ActivationEngine


def ab_sample_size(p0: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    p1 = min(p0 * (1 + rel_lift), 0.999)
    pbar = (p0 + p1) / 2
    n = 2 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2 * pbar * (1 - pbar) / max((p1 - p0) ** 2, 1e-12)
    return int(np.ceil(n))


def simulate(engine: ActivationEngine, df: pd.DataFrame, blanket_action: str = "Replenishment_Nudge") -> dict:
    """df needs: p, friction_index, margin_pct, pltv_est, domain."""
    dec = engine.decide(df["p"], df["friction_index"], df["margin_pct"], df["pltv_est"])
    dec["domain"] = df["domain"].values
    acts = engine.cfg["actions"]
    n = len(df)
    base_rep = float(df["p"].sum())
    pol_rep = float(dec["p_action"].sum())
    # blanket comparator: same action for everyone, no guardrails
    blanket_ecm = engine.ecm(blanket_action, df["p"].values, df["margin_pct"].values, df["pltv_est"].values)
    blanket_rep = float((df["p"] * (1 + acts[blanket_action]["rel_lift"])).sum())
    subsidy_saved = float(sum(acts["Suppress_Discount"]["subsidy_saved"] for a in dec["action"] if a == "Suppress_Discount"))
    by = dec.groupby("action").agg(n=("action", "size"), expected_dcm=("expected_dcm", "sum"),
                                   p_base=("p_base", "mean"), p_action=("p_action", "mean")).reset_index()
    by["share"] = by["n"] / n
    byq = dec.groupby("quadrant").agg(n=("quadrant", "size"), expected_dcm=("expected_dcm", "sum")).reset_index()
    byd = dec.groupby("domain").agg(n=("domain", "size"), expected_dcm=("expected_dcm", "sum"),
                                    p_base=("p_base", "mean"), p_action=("p_action", "mean")).reset_index()
    p0 = base_rep / n
    return {
        "n": n,
        "baseline_repeat_rate": p0,
        "policy_repeat_rate": pol_rep / n,
        "repeat_lift_pct": (pol_rep / base_rep - 1) * 100,
        "net_cm_policy": float(dec["expected_dcm"].sum()),
        "net_cm_blanket": float(blanket_ecm.sum()),
        "blanket_repeat_lift_pct": (blanket_rep / base_rep - 1) * 100,
        "subsidy_saved": subsidy_saved,
        "guardrail_share": float(dec["guardrail_applied"].mean()),
        "no_action_share": float((dec["action"] == "No_Action").mean()),
        "by_action": by.to_dict("records"),
        "by_quadrant": byq.to_dict("records"),
        "by_domain": byd.to_dict("records"),
        "ab_n_per_arm_at_policy_lift": ab_sample_size(
            p0, max((pol_rep / base_rep - 1), 1e-3), engine.cfg["ab"]["alpha"], engine.cfg["ab"]["power"]),
        "decisions": dec,
    }
