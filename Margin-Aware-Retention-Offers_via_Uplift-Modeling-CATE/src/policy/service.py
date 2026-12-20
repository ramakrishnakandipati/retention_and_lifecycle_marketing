"""Scoring / simulation service shared by the Flask API and the Streamlit UI."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.feature_engineering import FEATURES, load_modeling_frame
from src.models.dragonnet_cuda import DragonNetEnsemble
from src.models.trainer import ModelBundle
from src.policy import guardrails as gr
from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import force_xgb_cpu, get_device

_FILES = {"DragonNet": "dragonnet.pt", "TARNet": "tarnet.pt", "X-Learner": "x_learner.joblib",
          "DR-Learner": "dr_learner.joblib", "CausalForestDML": "causalforestdml.joblib"}

FEATURE_BOUNDS = {  # for validation + UI sliders: (min, max, default)
    "price_elasticity_idx": (0.05, 4.0, 1.2), "discount_sensitivity_ratio": (0.0, 1.0, 0.4),
    "trailing_12m_gross_margin_pct": (0.10, 0.75, 0.40), "avg_basket_gross_revenue": (10.0, 500.0, 100.0),
    "return_rate": (0.0, 1.0, 0.15), "ipt_acceleration_ratio": (0.2, 2.5, 0.95),
    "days_since_last_order": (1.0, 365.0, 50.0), "campaign_open_velocity": (0.0, 5.0, 1.1),
    "unsubscribe_risk_score": (0.0, 1.0, 0.1), "loyalty_points_to_threshold_ratio": (0.0, 1.5, 0.45),
}


class ValidationError(ValueError):
    pass


def validate_features(c: dict) -> dict:
    out = {}
    for f in FEATURES:
        if f not in c:
            raise ValidationError(f"missing feature '{f}'")
        try:
            v = float(c[f])
        except (TypeError, ValueError):
            raise ValidationError(f"feature '{f}' must be numeric")
        lo, hi, _ = FEATURE_BOUNDS[f]
        if not (lo <= v <= hi):
            raise ValidationError(f"feature '{f}'={v} outside allowed range [{lo}, {hi}]")
        out[f] = v
    out["favorite_category"] = str(c.get("favorite_category", "Home"))
    out["loyalty_tier"] = str(c.get("loyalty_tier", "Silver"))
    out["customer_id"] = str(c.get("customer_id", "ADHOC"))
    return out


class ScoringService:
    def __init__(self):
        self.cfg = load_config()
        mdir = output_dir("models")
        self.registry = json.loads((mdir / "registry.json").read_text())
        self.best = self.registry["best_model"]
        self.nuisance = joblib.load(mdir / "nuisance.joblib")
        force_xgb_cpu(self.nuisance)          # thread-safe CPU inference (see gpu_utils.force_xgb_cpu)
        self.models = {}
        self._pop = None
        self._scores = None
        self.hist_discount = self.cfg["data"]["historical_discount"]

    def load_model(self, name: str | None = None):
        name = name or self.best
        if name not in self.models:
            p = output_dir("models") / _FILES[name]
            m = DragonNetEnsemble.from_state(torch.load(p, weights_only=False)) if p.suffix == ".pt" else joblib.load(p)
            force_xgb_cpu(m)
            self.models[name] = ModelBundle(self.nuisance, m, name, self.registry)
        return self.models[name]

    # -- population (RCT-free, labels unused)
    def population(self) -> pd.DataFrame:
        if self._pop is None:
            self._pop = load_modeling_frame()
            self._scores = pd.read_parquet(output_dir("data") / "scores_best.parquet").set_index("customer_id")
        return self._pop

    def population_scores(self) -> pd.DataFrame:
        self.population()
        return self._scores

    # -- scoring
    def score_frame(self, feats: pd.DataFrame, discount: float, g: gr.GuardrailConfig, model: str | None = None,
                    audit: bool = False, offer_scale: bool = True) -> pd.DataFrame:
        X = feats[FEATURES].values.astype(float)
        p = self.load_model(model).predict(X, 0.05)
        tau = p["tau"]
        std = p["tau_std"]
        if offer_scale and abs(discount - self.hist_discount) > 1e-9:
            f = (discount / self.hist_discount) ** self.cfg["economics"]["dose_kappa"]
            tau, std = tau * f, std * f
        margin = feats["trailing_12m_gross_margin_pct"].values * feats["avg_basket_gross_revenue"].values
        dec = gr.apply_guardrails(feats["customer_id"].values, tau, std, p["p0"], margin,
                                  feats["avg_basket_gross_revenue"].values, discount, g, audit=audit)
        return dec

    # -- portfolio simulation on GPU tensors
    def simulate(self, discount: float, lcb_alpha: float, margin_floor: float, ghost_pct: float, model: str | None = None) -> dict:
        pop = self.population()
        sc = self._scores.loc[pop.customer_id]
        dev = get_device()
        f = (discount / self.hist_discount) ** self.cfg["economics"]["dose_kappa"]
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
        tau, std, p0 = t(sc.tau_r.values) * f, t(sc.tau_r_std.values) * f, t(sc.p0.values)
        M, G = t(pop.margin_per_renewal.values), t(pop.gross_basket_revenue.values)
        C = discount * G
        tau_m = tau * (M - C) - p0 * C
        from scipy.stats import norm
        z = float(norm.ppf(1 - lcb_alpha))
        lcb = tau_m - z * (M - C).abs() * std
        g = gr.GuardrailConfig.from_config(self.cfg, lcb_alpha=lcb_alpha, margin_floor=margin_floor, ghost_holdout_pct=ghost_pct)
        elig = (tau_m > 0) & (lcb > g.tau_min) & ((M - C) >= margin_floor * G)
        bucket = t([gr.ghost_bucket(c, g.ghost_salt) for c in pop.customer_id.values])
        pi_star = (elig & (bucket >= ghost_pct)).float()
        pi_churn = ((1 - p0) >= self.cfg["policy"]["churn_threshold"]).float()
        pi_blanket = torch.ones_like(p0)
        pi_naive = (tau > 0).float()
        base = float((p0 * M).sum())
        n = len(pop)
        out = {"n_customers": n, "baseline_net_margin": base, "discount": discount, "policies": {}}
        for name, pi in (("blanket", pi_blanket), ("churn_only", pi_churn), ("naive_uplift", pi_naive), ("margin_aware", pi_star)):
            lift = float((pi * tau_m).sum())
            spend = float((pi * (p0 + tau) * C).sum())
            cannib = float((pi * p0 * C).sum())
            out["policies"][name] = {"treat_rate": float(pi.mean()), "incremental_net_margin": lift,
                                     "portfolio_net_margin": base + lift, "pct_vs_baseline": lift / base * 100,
                                     "incentive_spend": spend, "cannibalized_margin": cannib,
                                     "roi": lift / spend if spend > 0 else None}
        ma, bl, ch = out["policies"]["margin_aware"], out["policies"]["blanket"], out["policies"]["churn_only"]
        out["cannibalization_saved_vs_blanket"] = bl["cannibalized_margin"] - ma["cannibalized_margin"]
        out["net_margin_gain_vs_blanket"] = ma["incremental_net_margin"] - bl["incremental_net_margin"]
        out["net_margin_gain_vs_churn_only"] = ma["incremental_net_margin"] - ch["incremental_net_margin"]
        out["roi_lift_vs_blanket"] = (ma["roi"] or 0) - (bl["roi"] or 0)
        out["guardrails"] = g.as_dict()
        out["note"] = ("Model-estimated expected values over all customers; discount depths other than the "
                       f"historical {self.hist_discount:.0%} use the dose-response assumption tau_R(d)=tau_R(d0)*(d/d0)^kappa.")
        return out


@lru_cache(maxsize=1)
def get_service() -> ScoringService:
    return ScoringService()


PERSONAS = {
    "Persuadable": {"price_elasticity_idx": 2.1, "discount_sensitivity_ratio": 0.64, "trailing_12m_gross_margin_pct": 0.58,
                    "avg_basket_gross_revenue": 122.0, "return_rate": 0.08, "ipt_acceleration_ratio": 0.95,
                    "days_since_last_order": 40.0, "campaign_open_velocity": 1.4, "unsubscribe_risk_score": 0.0,
                    "loyalty_points_to_threshold_ratio": 0.39, "favorite_category": "Beauty", "loyalty_tier": "Gold"},
    "Sure Thing": {"price_elasticity_idx": 0.8, "discount_sensitivity_ratio": 0.23, "trailing_12m_gross_margin_pct": 0.40,
                   "avg_basket_gross_revenue": 99.0, "return_rate": 0.07, "ipt_acceleration_ratio": 1.2,
                   "days_since_last_order": 14.0, "campaign_open_velocity": 1.6, "unsubscribe_risk_score": 0.0,
                   "loyalty_points_to_threshold_ratio": 0.68, "favorite_category": "Grocery", "loyalty_tier": "Platinum"},
    "Lost Cause": {"price_elasticity_idx": 1.2, "discount_sensitivity_ratio": 0.43, "trailing_12m_gross_margin_pct": 0.30,
                   "avg_basket_gross_revenue": 74.0, "return_rate": 0.28, "ipt_acceleration_ratio": 0.6,
                   "days_since_last_order": 103.0, "campaign_open_velocity": 0.38, "unsubscribe_risk_score": 0.0,
                   "loyalty_points_to_threshold_ratio": 0.25, "favorite_category": "Fashion", "loyalty_tier": "Bronze"},
    "Sleeping Dog": {"price_elasticity_idx": 1.0, "discount_sensitivity_ratio": 0.25, "trailing_12m_gross_margin_pct": 0.33,
                     "avg_basket_gross_revenue": 99.0, "return_rate": 0.12, "ipt_acceleration_ratio": 1.0,
                     "days_since_last_order": 31.0, "campaign_open_velocity": 0.88, "unsubscribe_risk_score": 0.63,
                     "loyalty_points_to_threshold_ratio": 0.45, "favorite_category": "Electronics", "loyalty_tier": "Silver"},
}
