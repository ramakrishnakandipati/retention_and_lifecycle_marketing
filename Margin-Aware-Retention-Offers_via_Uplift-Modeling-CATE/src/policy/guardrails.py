r"""Economic guardrails: quadrants, expected net lift, LCB filter, margin floor, ghost holdout.

Economics (all per customer, per renewal cycle)::

    M  = gross margin per renewal before the incentive      (basket * gross_margin_pct)
    G  = gross basket revenue
    C  = discount * G                                        (incentive cost, paid by every redeemer)
    P0 = P(R=1 | T=0, x)       tau_R = P(R=1|T=1,x) - P0

$$\text{ENL}(x)=\tau_R M-(P_0+\tau_R)C=\tau_R (M-C)-P_0 C=\tau_{\text{margin}}(x)$$

Activation rule (spec eq. 5):
$$\pi^*(x)=\mathbb{I}\big(\hat\tau_{\text{margin}}>0\land\hat\tau_{\text{LCB},1-\alpha}>\tau_{\min}\land (M-C)\ge\gamma_{\text{floor}}G\big)$$
A deterministic SHA-256 hash of the customer id assigns ``ghost_holdout_pct`` of otherwise
eligible customers to a suppressed ghost holdout (audited in ``outputs/logs/holdout_audit.jsonl``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.utils.config import load_config, output_dir

QUADRANTS = ["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]


@dataclass
class GuardrailConfig:
    lcb_alpha: float = 0.05
    tau_min: float = 0.0
    margin_floor: float = 0.15
    ghost_holdout_pct: float = 0.05
    ghost_salt: str = "margin-aware-retention-v1"
    persuadable_tau_r: float = 0.08
    sleeping_dog_tau_r: float = -0.03
    sure_thing_p0: float = 0.65

    @classmethod
    def from_config(cls, cfg: dict | None = None, **overrides) -> "GuardrailConfig":
        g = (cfg or load_config())["guardrails"]
        q = g["quadrants"]
        base = dict(lcb_alpha=g["lcb_alpha"], tau_min=g["tau_min"], margin_floor=g["margin_floor"],
                    ghost_holdout_pct=g["ghost_holdout_pct"], ghost_salt=g["ghost_salt"],
                    persuadable_tau_r=q["persuadable_tau_r"], sleeping_dog_tau_r=q["sleeping_dog_tau_r"],
                    sure_thing_p0=q["sure_thing_p0"])
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


# ------------------------------------------------------------------ economics
def incentive_cost(gross_basket, discount):
    return np.asarray(gross_basket) * discount


def net_margin_cate(tau_r, p0, margin, cost):
    """tau_margin = tau_R (M - C) - P0 C  (== Expected Net Lift)."""
    return tau_r * (margin - cost) - p0 * cost


def expected_net_lift(tau_r, p0, margin, cost):
    """Decomposed form: incremental gross profit minus incentive cost over *all* redeemers."""
    return tau_r * margin - (p0 + tau_r) * cost


def scale_tau_for_discount(tau_r, discount, hist_discount, kappa):
    """Dose-response assumption used only by the simulator / API for non-historical depths."""
    return np.asarray(tau_r) * (max(discount, 1e-9) / hist_discount) ** kappa


def ghost_bucket(customer_id: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{customer_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def is_ghost(customer_id: str, pct: float, salt: str) -> bool:
    return ghost_bucket(customer_id, salt) < pct


def classify_quadrant(tau_r, p0, g: GuardrailConfig) -> np.ndarray:
    tau_r, p0 = np.asarray(tau_r), np.asarray(p0)
    out = np.full(tau_r.shape, "Lost Cause", dtype=object)
    out[(tau_r < g.persuadable_tau_r) & (tau_r > g.sleeping_dog_tau_r) & (p0 >= g.sure_thing_p0)] = "Sure Thing"
    out[tau_r >= g.persuadable_tau_r] = "Persuadable"
    out[tau_r <= g.sleeping_dog_tau_r] = "Sleeping Dog"
    return out


# ------------------------------------------------------------------ main entry
def apply_guardrails(customer_id, tau_r, tau_std, p0, margin, gross, discount: float,
                     g: GuardrailConfig | None = None, audit: bool = False) -> pd.DataFrame:
    """Vectorised guardrail pass. Returns one row per customer with the full decision trace."""
    g = g or GuardrailConfig.from_config()
    cid = np.asarray(customer_id).astype(str)
    tau_r, tau_std, p0 = (np.asarray(a, dtype=float) for a in (tau_r, tau_std, p0))
    margin, gross = np.asarray(margin, dtype=float), np.asarray(gross, dtype=float)
    cost = incentive_cost(gross, discount)
    z = float(norm.ppf(1 - g.lcb_alpha))
    unit = margin - cost                       # d tau_margin / d tau_R
    tau_m = net_margin_cate(tau_r, p0, margin, cost)
    se_m = np.abs(unit) * tau_std
    lcb = tau_m - z * se_m
    lo95, hi95 = tau_m - 1.96 * se_m, tau_m + 1.96 * se_m
    quad = classify_quadrant(tau_r, p0, g)

    pos_ok = tau_m > 0
    lcb_ok = lcb > g.tau_min
    floor_ok = unit >= g.margin_floor * gross
    eligible = pos_ok & lcb_ok & floor_ok
    ghost = np.array([is_ghost(c, g.ghost_holdout_pct, g.ghost_salt) for c in cid])
    send = eligible & ~ghost

    reasons = []
    for i in range(len(cid)):
        r = []
        if quad[i] == "Sleeping Dog":
            r.append("SLEEPING_DOG_HARM")
        if quad[i] == "Sure Thing":
            r.append("SURE_THING_CANNIBALIZATION")
        if quad[i] == "Lost Cause":
            r.append("LOST_CAUSE_NO_RESPONSE")
        if not pos_ok[i]:
            r.append("NEGATIVE_NET_LIFT")
        if not lcb_ok[i]:
            r.append("LCB_BELOW_THRESHOLD")
        if not floor_ok[i]:
            r.append("MARGIN_FLOOR_BREACH")
        if eligible[i] and ghost[i]:
            r.append("GHOST_HOLDOUT")
        reasons.append("|".join(r) if r else "APPROVED")

    df = pd.DataFrame({
        "customer_id": cid, "quadrant": quad, "p0": p0, "tau_r": tau_r, "tau_r_std": tau_std,
        "margin_per_renewal": margin, "gross_basket": gross, "incentive_cost": cost,
        "tau_margin": tau_m, "tau_margin_lo95": lo95, "tau_margin_hi95": hi95, "tau_margin_lcb": lcb,
        "expected_net_lift": expected_net_lift(tau_r, p0, margin, cost),
        "post_discount_margin_pct": unit / np.maximum(gross, 1e-9),
        "flag_positive_cate": pos_ok, "flag_lcb_ok": lcb_ok, "flag_margin_floor_ok": floor_ok,
        "is_eligible": eligible, "is_ghost_holdout": ghost & eligible,
        "action": np.where(send, "SEND_OFFER", "SUPPRESS"), "reasons": reasons,
        # expected spend if offered (all redeemers pay the discount)
        "expected_incentive_spend": (p0 + tau_r) * cost,
        "cannibalized_margin": p0 * cost,
    })
    if audit and df["is_ghost_holdout"].any():
        log_ghost_audit(df[df["is_ghost_holdout"]], discount, g)
    return df


def log_ghost_audit(rows: pd.DataFrame, discount: float, g: GuardrailConfig) -> None:
    path = output_dir("logs") / "holdout_audit.jsonl"
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as f:
        for r in rows.itertuples():
            f.write(json.dumps({
                "ts": ts, "customer_id": r.customer_id, "event": "GHOST_HOLDOUT_SUPPRESSED",
                "would_have_sent": True, "quadrant": r.quadrant, "tau_margin": round(float(r.tau_margin), 4),
                "tau_margin_lcb": round(float(r.tau_margin_lcb), 4), "discount": discount,
                "ghost_pct": g.ghost_holdout_pct,
            }) + "\n")
