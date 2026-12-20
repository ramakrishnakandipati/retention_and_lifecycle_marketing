r"""Proactive guardrail & policy engine.

Trigger:   $\mathbb I(\hat S(t|x)<\tau_{seg})\land\mathbb I(\partial_t\hat h(t|x)>0)$
Margin:    $\Delta\hat S_i\cdot\widehat{pLTV}_i> C_{inc}(a)+\hat S(t|x_i)\,C_{cann}(a)$,
           with $\hat S_a(u)=\hat S(u)^{m_a}$ (proportional-hazards action effect $m_a$).
Tenure:    $\Delta\mathbb E[T\mid a]=\int_0^{T_{max}}\big(\hat S(u|do(a))-\hat S(u|do(0))\big)du$.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.models.base import BaseSurvivalModel
from src.utils.config import load_config

QUADRANTS = ("PROACTIVE_SAVE", "SURE_THING", "WATCHLIST", "LOST_CAUSE")


@dataclass(frozen=True)
class Offer:
    name: str
    cost: float
    cannibalization: float
    hazard_multiplier: float


@dataclass
class GuardrailConfig:
    tau_seg: float = 0.65
    sure_thing: float = 0.80
    lost_cause: float = 0.25
    decision_day: float = 30.0
    margin_horizon: float = 90.0
    tenure_horizon: float = 365.0
    offers: tuple[Offer, ...] = ()

    @staticmethod
    def from_config(**overrides: Any) -> "GuardrailConfig":
        g = load_config()["guardrails"]
        offers = tuple(Offer(o["name"], o["cost"], o["cannibalization"], o["hazard_multiplier"]) for o in g["offers"])
        cfg = GuardrailConfig(g["tau_seg"], g["sure_thing"], g["lost_cause"], g["decision_day"], g["margin_horizon"],
                              g["tenure_horizon"], offers)
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg


def naive_offer() -> Offer:
    o = load_config()["guardrails"]["naive"]["offer"]
    return Offer(o["name"], o["cost"], o["cannibalization"], o["hazard_multiplier"])


def tenure_extension(S_grid: np.ndarray, grid: np.ndarray, multiplier: float) -> np.ndarray:
    r"""$\Delta\mathbb E[T]=\int (S^{m}-S)\,du$ per row (trapezoid)."""
    g = np.concatenate([[0.0], grid])
    one = np.ones((S_grid.shape[0], 1))
    Sx = np.concatenate([one, np.clip(S_grid, 0, 1)], axis=1)
    return np.trapezoid(Sx ** multiplier - Sx, g, axis=1)


def evaluate_offers(S_t: np.ndarray, S_m: np.ndarray, pltv: np.ndarray, cfg: GuardrailConfig) -> dict[str, np.ndarray]:
    """For each offer: ΔS(margin horizon), net margin. Returns arrays shaped (n, n_offers)."""
    dS = np.stack([S_m ** o.hazard_multiplier - S_m for o in cfg.offers], axis=1)
    cost = np.array([o.cost for o in cfg.offers])[None, :]
    cann = np.array([o.cannibalization for o in cfg.offers])[None, :]
    net = dS * pltv[:, None] - cost - S_t[:, None] * cann
    return {"delta_S": dS, "net_margin": net}


def decide(model: BaseSurvivalModel, X: pd.DataFrame, pltv: np.ndarray, cfg: GuardrailConfig | None = None,
           S_cache: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Classify each customer into a lifecycle quadrant and choose the best (max net margin) qualifying offer."""
    cfg = cfg or GuardrailConfig.from_config()
    grid = np.arange(1.0, cfg.tenure_horizon + 1)
    S_grid = np.clip(model.predict_survival_function(X, grid), 0, 1)
    S_grid = np.minimum.accumulate(S_grid, axis=1)
    at = lambda d: S_grid[:, int(round(d)) - 1]
    S_t, S_m = at(cfg.decision_day), at(cfg.margin_horizon)
    slope = model.hazard_slope(X, cfg.decision_day)
    ev = evaluate_offers(S_t, S_m, np.asarray(pltv, float), cfg)
    net = ev["net_margin"]
    ok = net > 0
    best = np.where(ok, net, -np.inf).argmax(1)
    any_ok = ok.any(1)
    max_cost = max(o.cost for o in cfg.offers)  # blocks high-cost subsidies on low-value, very-low-S customers

    quad = np.full(len(X), "WATCHLIST", dtype=object)
    sure = S_t >= cfg.sure_thing
    lost = (S_t < cfg.lost_cause) & ((np.asarray(pltv) < max_cost) | ~any_ok)  # unprofitable to save
    save = (~sure) & (~lost) & (S_t < cfg.tau_seg) & (slope > 0) & any_ok
    quad[sure], quad[lost], quad[save] = "SURE_THING", "LOST_CAUSE", "PROACTIVE_SAVE"
    idx = np.arange(len(X))
    offer_names = np.array([o.name for o in cfg.offers], dtype=object)
    mult = np.array([o.hazard_multiplier for o in cfg.offers])
    cost = np.array([o.cost for o in cfg.offers]) + 0.0
    cann = np.array([o.cannibalization for o in cfg.offers])
    out = pd.DataFrame({
        "quadrant": quad, "S_decision": S_t, f"S_{int(cfg.margin_horizon)}d": S_m, "hazard_slope": slope,
        "offer": np.where(save, offer_names[best], "NONE"),
        "offer_idx": np.where(save, best, -1),
        "incentive_cost": np.where(save, cost[best], 0.0),
        "cannibalization_cost": np.where(save, S_t * cann[best], 0.0),
        "delta_S_margin": np.where(save, ev["delta_S"][idx, best], 0.0),
        "net_margin_delta": np.where(save, net[idx, best], 0.0),
        "expected_tenure_lift_days": np.where(save, _lift(S_grid, grid, mult[best]), 0.0),
    }, index=X.index)
    out["next_action"] = out["quadrant"].map({
        "PROACTIVE_SAVE": "Send targeted retention offer", "SURE_THING": "Suppress promo; send zero-cost status nudge",
        "WATCHLIST": "No incentive; re-score hazard tomorrow", "LOST_CAUSE": "Block high-cost subsidy; margin protect"})
    return out


def _lift(S_grid, grid, m_vec) -> np.ndarray:
    g = np.concatenate([[0.0], grid])
    Sx = np.concatenate([np.ones((S_grid.shape[0], 1)), S_grid], axis=1)
    return np.trapezoid(Sx ** m_vec[:, None] - Sx, g, axis=1)


# ----------------------------------------------------------------------------------------------
# Portfolio simulation against the synthetic ground truth
# ----------------------------------------------------------------------------------------------
def _realised(df: pd.DataFrame, treated: np.ndarray, mult: np.ndarray, cost: np.ndarray, cann: np.ndarray,
              cfg: GuardrailConfig, base_rmst: np.ndarray, pltv: np.ndarray) -> dict[str, float]:
    """True (ground-truth) outcomes of a treatment assignment."""
    from src.data.synthetic_generator import rmst, true_survival

    grid = np.arange(1.0, cfg.tenure_horizon + 1)
    n = len(df)
    idx = np.flatnonzero(treated)
    if len(idx) == 0:
        return dict(n_treated=0, pct_treated=0.0, spend=0.0, tenure_lift_pct_portfolio=0.0, tenure_lift_pct_targeted=0.0,
                    net_margin=0.0, avg_tenure_days_gained=0.0)
    sub = df.iloc[idx]
    gain = np.zeros(len(idx))
    dS = np.zeros(len(idx))
    for m in np.unique(mult[idx]):
        sel = mult[idx] == m
        Sa = true_survival(sub[sel], grid, float(m))
        gain[sel] = rmst(Sa, grid) - base_rmst[idx][sel]
        i90 = int(cfg.margin_horizon) - 1
        dS[sel] = Sa[:, i90] - true_survival(sub[sel], grid, 1.0)[:, i90]
    S30 = true_survival(sub, np.array([cfg.decision_day]), 1.0)[:, 0]
    spend = float(np.sum(cost[idx] + S30 * cann[idx]))
    margin = float(np.sum(dS * pltv[idx]) - spend)
    return dict(n_treated=int(len(idx)), pct_treated=float(len(idx) / n), spend=spend,
                tenure_lift_pct_portfolio=float(gain.sum() / base_rmst.sum() * 100),
                tenure_lift_pct_targeted=float(gain.sum() / base_rmst[idx].sum() * 100),
                net_margin=margin, avg_tenure_days_gained=float(gain.mean()))


def simulate_policy(model: BaseSurvivalModel, X: pd.DataFrame, df: pd.DataFrame, cfg: GuardrailConfig | None = None,
                    budget: float | None = None, churn_prob_threshold: float | None = None) -> dict[str, Any]:
    """Compare survival margin-guarded targeting with the naive binary 30-day churn threshold baseline."""
    from src.data.synthetic_generator import rmst, true_survival

    cfg = cfg or GuardrailConfig.from_config()
    ncfg = load_config()["guardrails"]["naive"]
    thr = churn_prob_threshold if churn_prob_threshold is not None else ncfg["churn_prob_threshold"]
    pltv = df["predicted_ltv_net_margin"].to_numpy(float)
    grid = np.arange(1.0, cfg.tenure_horizon + 1)
    base_rmst = rmst(true_survival(df, grid, 1.0), grid)
    d = decide(model, X, pltv, cfg)
    n = len(df)

    save = (d["quadrant"] == "PROACTIVE_SAVE").to_numpy()
    if budget is not None and save.any():  # greedy by net margin per unit cost under a budget cap
        order = np.argsort(-(d["net_margin_delta"].to_numpy() / np.maximum(d["incentive_cost"].to_numpy(), 1e-9)))
        spent, keep = 0.0, np.zeros(n, bool)
        for i in order:
            if not save[i]:
                continue
            c = d["incentive_cost"].iat[i] + d["cannibalization_cost"].iat[i]
            if spent + c <= budget:
                keep[i], spent = True, spent + c
        save = keep
    omult = np.array([o.hazard_multiplier for o in cfg.offers])
    ocost = np.array([o.cost for o in cfg.offers])
    ocann = np.array([o.cannibalization for o in cfg.offers])
    oi = np.clip(d["offer_idx"].to_numpy(), 0, None)
    surv = _realised(df, save, omult[oi], ocost[oi], ocann[oi], cfg, base_rmst, pltv)

    no = naive_offer()
    S30 = np.clip(model.predict_survival_function(X, np.array([float(ncfg["horizon_day"])])), 0, 1)[:, 0]
    naive_t = (1 - S30) > thr
    naive = _realised(df, naive_t, np.full(n, no.hazard_multiplier), np.full(n, no.cost), np.full(n, no.cannibalization),
                      cfg, base_rmst, pltv)
    spend_saved = (1 - surv["spend"] / naive["spend"]) * 100 if naive["spend"] > 0 else 0.0
    return {
        "n": n, "tau_seg": cfg.tau_seg, "budget": budget, "naive_churn_prob_threshold": thr,
        "quadrant_counts": {q: int((d["quadrant"] == q).sum()) for q in QUADRANTS},
        "survival_policy": surv, "naive_policy": naive,
        "promo_spend_saved_pct": float(spend_saved),
        "tenure_lift_pct": surv["tenure_lift_pct_targeted"],
        "decisions": d,
    }


def pareto_frontier(model: BaseSurvivalModel, X: pd.DataFrame, df: pd.DataFrame, taus=None, thresholds=None,
                    cfg: GuardrailConfig | None = None) -> pd.DataFrame:
    """Spend vs. realised net margin / tenure for both policies across their respective threshold sweeps."""
    cfg = cfg or GuardrailConfig.from_config()
    taus = np.linspace(0.2, 0.9, 8) if taus is None else taus
    thresholds = np.linspace(0.1, 0.8, 8) if thresholds is None else thresholds
    rows = []
    for t in taus:
        c = GuardrailConfig(**{**cfg.__dict__, "tau_seg": float(t)})
        r = simulate_policy(model, X, df, c, churn_prob_threshold=0.5)
        rows.append({"policy": "Survival margin-guarded", "threshold": float(t), **r["survival_policy"]})
    base = simulate_policy(model, X, df, cfg)
    for th in thresholds:
        r = simulate_policy(model, X, df, cfg, churn_prob_threshold=float(th))
        rows.append({"policy": "Naive binary 30-day churn", "threshold": float(th), **r["naive_policy"]})
    return pd.DataFrame(rows)
