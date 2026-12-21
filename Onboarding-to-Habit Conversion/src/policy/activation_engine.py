"""Propensity x Friction 4-quadrant router with margin guardrail.

Quadrants use calibrated $\\hat p_i\\ge\\tau_p$ and friction index $\\Phi_i\\ge\\tau_\\Phi$.
Expected net incremental contribution for action $a$:
$$\\mathbb E[\\Delta CM_i(a)]=\\big(\\hat p_i(a)-\\hat p_i(0)\\big)\\,m_i\\,\\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)+s(a),
\\qquad \\hat p_i(a)=\\hat p_i(0)\\,(1+\\lambda_a)$$
with $\\lambda_a$ the assumed relative lift and $s(a)$ the discount subsidy avoided (Suppress_Discount).
Guardrail: if $\\mathbb E[\\Delta CM_i(a_{matrix})]\\le\\gamma$, fall back to Low_Cost_Cadence, else No_Action.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

ACTIONS = ["Suppress_Discount", "Replenishment_Nudge", "Service_Recovery", "Low_Cost_Cadence"]
QUADRANTS = {
    "high_p_low_f": "Q1 High propensity / Low friction",
    "high_p_high_f": "Q2 High propensity / High friction",
    "low_p_high_f": "Q3 Low propensity / High friction",
    "low_p_low_f": "Q4 Low propensity / Low friction",
}


class ActivationEngine:
    def __init__(self, policy_cfg: dict, overrides: dict | None = None):
        self.cfg = copy.deepcopy(policy_cfg)
        if overrides:
            for k, v in overrides.items():
                if k == "actions":
                    for a, d in v.items():
                        self.cfg["actions"][a].update(d)
                elif k == "matrix":
                    self.cfg["matrix"].update(v)
                else:
                    self.cfg[k] = v

    def quadrant(self, p, phi_friction) -> np.ndarray:
        hp = np.asarray(p) >= self.cfg["p_high"]
        hf = np.asarray(phi_friction) >= self.cfg["friction_high"]
        return np.where(hp & ~hf, "high_p_low_f", np.where(hp & hf, "high_p_high_f",
                        np.where(~hp & hf, "low_p_high_f", "low_p_low_f")))

    def ecm(self, action: str, p, margin, pltv) -> np.ndarray:
        a = self.cfg["actions"][action]
        dp = np.asarray(p) * a["rel_lift"]
        return dp * np.asarray(margin) * np.asarray(pltv) - a["incentive_cost"] - a["channel_cost"] + a["subsidy_saved"]

    def decide(self, p, phi_friction, margin, pltv) -> pd.DataFrame:
        p, phi, margin, pltv = (np.asarray(x, float) for x in (p, phi_friction, margin, pltv))
        quad = self.quadrant(p, phi)
        gamma = self.cfg.get("min_margin", 0.0)
        ecm_by = {a: self.ecm(a, p, margin, pltv) for a in ACTIONS}
        planned = np.array([self.cfg["matrix"][q] for q in quad], dtype=object)
        planned_ecm = np.select([planned == a for a in ACTIONS], [ecm_by[a] for a in ACTIONS])
        ok = planned_ecm > gamma
        fb_ok = ecm_by["Low_Cost_Cadence"] > gamma
        action = np.where(ok, planned, np.where(fb_ok, "Low_Cost_Cadence", "No_Action")).astype(object)
        ecm_final = np.where(ok, planned_ecm, np.where(fb_ok, ecm_by["Low_Cost_Cadence"], 0.0))
        lift = np.array([self.cfg["actions"][a]["rel_lift"] if a in self.cfg["actions"] else 0.0 for a in action])
        return pd.DataFrame({
            "quadrant": quad, "planned_action": planned, "action": action, "guardrail_applied": ~ok,
            "expected_dcm": ecm_final, "p_base": p, "p_action": np.clip(p * (1 + lift), 0, 1), "friction_index": phi,
        })
