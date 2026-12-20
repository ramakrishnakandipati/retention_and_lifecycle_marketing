"""Shared inference service used by the Flask API and the Streamlit workbench.

Loads the preprocessor, trained models and registry from ``outputs/models`` and exposes
survival prediction, guardrail recommendation (with LLM/fallback copy) and policy simulation.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.decision_engine.guardrails import GuardrailConfig, decide, simulate_policy
from src.features.survival_features import DISPLAY, FEATURE_COLS, FeaturePreprocessor, compute_features
from src.models.base import BaseSurvivalModel
from src.models.cox_rsf import CoxPHModel
from src.models.deepsurv_gpu import DeepHitGPU, DeepSurvGPU
from src.models.ensemble_calibrator import EnsembleCalibrator
from src.models.xgb_survival_gpu import XGBSurvivalGPU
from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import gpu_status
from src.utils.llm_client import LocalLLM, lexicon_sentiment

TIMES = np.array([7.0, 14.0, 30.0, 60.0, 90.0, 180.0])
DRIVER_TEXT = {
    "ipt_ratio": "a longer gap than usual since the last purchase/stay",
    "ipt_acceleration": "slowing visit/order cadence (IPT acceleration)",
    "email_open_velocity_ratio": "falling email engagement",
    "app_session_slope_14d": "declining app activity",
    "points_redemption_dormancy_days": "dormant loyalty points",
    "points_to_reward_ratio": "points far from the next reward",
    "post_stay_support_sentiment": "negative recent support experience",
    "unresolved_ticket_flag": "an unresolved support ticket",
}
_LOADERS = {"cox_ph": lambda p: CoxPHModel.load(p), "rsf": lambda p: BaseSurvivalModel.load(p),
            "xgb_cox": XGBSurvivalGPU.load, "xgb_aft": XGBSurvivalGPU.load,
            "deepsurv": DeepSurvGPU.load, "deephit": DeepHitGPU.load}


class ModelsNotTrained(RuntimeError):
    pass


class SurvivalService:
    def __init__(self, out: Path | None = None, llm: LocalLLM | None = None):
        self.out = Path(out) if out else output_dir()
        self.llm = llm or LocalLLM()
        self._lock = threading.Lock()
        self.registry: dict[str, Any] | None = None
        self.pre: FeaturePreprocessor | None = None
        self.models: dict[str, BaseSurvivalModel] = {}
        self.model: BaseSurvivalModel | None = None
        self.risk_ref: np.ndarray | None = None
        self._sim_cache: tuple[pd.DataFrame, pd.DataFrame] | None = None

    # ---- loading ------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return (self.out / "models" / "registry.json").exists()

    def load(self) -> "SurvivalService":
        with self._lock:
            if self.model is not None:
                return self
            reg_path = self.out / "models" / "registry.json"
            if not reg_path.exists():
                raise ModelsNotTrained("No trained models found - run `python -m src.pipeline.train_and_evaluate` first.")
            self.registry = json.loads(reg_path.read_text())
            mdir = self.out / "models"
            self.pre = FeaturePreprocessor.load(mdir / "preprocessor.joblib")
            best = self.registry["best_model"]
            need = list(self.registry["ensemble"]["weights"]) if best == "ensemble" else [best]
            for name in need:
                self.models[name] = _LOADERS[name](str(mdir / self.registry["files"][name]))
            if best == "ensemble":
                spec = self.registry["ensemble"]
                self.model = EnsembleCalibrator(self.models, spec["weights"], spec["gamma"])
            else:
                self.model = self.models[best]
            ref = mdir / "risk_reference.npy"
            self.risk_ref = np.load(ref) if ref.exists() else None
            return self

    def model_versions(self) -> dict[str, str]:
        if not self.registry:
            return {}
        return {**self.registry.get("versions", {}), "best": self.registry["best_model"]}

    def health(self) -> dict[str, Any]:
        return {"status": "ok" if self.ready else "degraded", "models_trained": self.ready,
                "model_versions": self.model_versions(), "gpu": gpu_status(),
                "llm": {"available": self.llm.is_available(), "base_url": self.llm.base_url, "model": self.llm.model,
                        "fallback_active": not self.llm.is_available()}}

    # ---- feature construction -----------------------------------------------
    def featurize(self, records: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (standardised model matrix, display-unit feature frame) from customer payloads."""
        self.load()
        mean = self.pre.mean_
        rows = []
        for r in records:
            sent = r.get("post_stay_support_sentiment")
            if sent is None:
                txt = r.get("ticket_text") or ""
                sent = self.llm.score_ticket_sentiment(txt)["sentiment"] if txt else 0.0
            month = int(r.get("season_month", 6))
            rows.append({
                "ipt_ratio": r.get("ipt_ratio", 1.0), "ipt_acceleration": r.get("ipt_acceleration", 0.0),
                "email_open_velocity_ratio": r.get("email_open_velocity_ratio", 1.0),
                "app_session_slope_14d": r.get("app_session_slope_14d", 0.0),
                "points_redemption_dormancy_days": r.get("points_redemption_dormancy_days", 30.0),
                "points_to_reward_ratio": r.get("points_to_reward_ratio", 0.5),
                "post_stay_support_sentiment": sent, "unresolved_ticket_flag": float(r.get("unresolved_ticket_flag", 0)),
                "is_hotel": float(r.get("vertical", "hotel_loyalty") == "hotel_loyalty"),
                "loyalty_tier": float(r.get("loyalty_tier", 0)), "tenure_months": float(r.get("tenure_months", mean["tenure_months"])),
                "season_sin": np.sin(2 * np.pi * month / 12), "season_cos": np.cos(2 * np.pi * month / 12)})
        F = pd.DataFrame(rows, columns=FEATURE_COLS)
        return self.pre.transform(F), F

    # ---- API operations -------------------------------------------------------
    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        X, _ = self.featurize(records)
        grid = np.arange(1.0, 366.0)
        S = np.minimum.accumulate(np.clip(self.model.predict_survival_function(X, grid), 0, 1), axis=1)
        H = self.model.predict_hazard(X, TIMES)
        risk = self.model.predict_risk_score(X)
        pct = (np.searchsorted(self.risk_ref, risk) / len(self.risk_ref) * 100) if self.risk_ref is not None else np.full(len(X), np.nan)
        out = []
        for i, r in enumerate(records):
            below = np.flatnonzero(S[i] < 0.5)
            out.append({
                "customer_id": r.get("customer_id"),
                "times_days": TIMES.astype(int).tolist(),
                "survival": {str(int(t)): float(S[i, int(t) - 1]) for t in TIMES},
                "hazard": {str(int(t)): float(H[i, j]) for j, t in enumerate(TIMES)},
                "median_remaining_lifetime_days": float(grid[below[0]]) if len(below) else None,
                "median_censored_beyond_days": None if len(below) else 365,
                "risk_percentile": float(pct[i])})
        return out

    def drivers(self, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
        """Top risk-increasing covariates per row using Cox log-hazard contributions beta_j * z_j."""
        cox = self.models.get("cox_ph") or CoxPHModel.load(str(self.out / "models" / self.registry["files"]["cox_ph"]))
        self.models["cox_ph"] = cox
        beta = cox.fitter.params_[X.columns].to_numpy()
        contrib = X.to_numpy() * beta[None, :]
        res = []
        for row in contrib:
            order = np.argsort(-row)
            res.append([DRIVER_TEXT[X.columns[j]] for j in order if X.columns[j] in DRIVER_TEXT and row[j] > 0.05][:k])
        return res

    def recommend(self, records: list[dict[str, Any]], with_copy: bool = True, **overrides: Any) -> list[dict[str, Any]]:
        X, F = self.featurize(records)
        pltv = np.array([float(r.get("predicted_ltv_net_margin", 300.0)) for r in records])
        cfg = GuardrailConfig.from_config(**overrides)
        d = decide(self.model, X, pltv, cfg)
        drv = self.drivers(X)
        out = []
        for i, r in enumerate(records):
            row = d.iloc[i]
            copy = (self.llm.generate_offer_copy({"quadrant": row.quadrant, "offer": None if row.offer == "NONE" else row.offer,
                                                  "vertical": r.get("vertical", "hotel_loyalty"), "drivers": drv[i]})
                    if with_copy else {"text": "", "source": "skipped"})
            out.append({
                "customer_id": r.get("customer_id"), "quadrant": row.quadrant,
                "survival_at_decision_day": float(row.S_decision), "hazard_slope": float(row.hazard_slope),
                "recommended_offer": row.offer, "incentive_cost": float(row.incentive_cost),
                "expected_tenure_lift_days": float(row.expected_tenure_lift_days),
                "net_margin_delta": float(row.net_margin_delta), "next_action": row.next_action,
                "top_drivers": drv[i], "outreach_copy": copy["text"], "copy_source": copy["source"]})
        return out

    def load_all(self) -> dict[str, BaseSurvivalModel]:
        """Load every trained component model (used for the per-model comparison in the end-to-end flow)."""
        self.load()
        mdir = self.out / "models"
        for name, fn in self.registry["files"].items():
            if name in _LOADERS and name not in self.models:
                try:
                    self.models[name] = _LOADERS[name](str(mdir / fn))
                except Exception:  # noqa: BLE001 - a missing component must not break the flow view
                    continue
        return self.models

    def flow_examples(self, per_quadrant: int = 1) -> list[dict[str, Any]]:
        """Deterministic, real held-out customers for the end-to-end flow: one per (vertical, quadrant).

        The customer nearest the quadrant's median S(30) is chosen, preferring rows that carry ticket text.
        """
        X, raw = self._sim_data()
        d = decide(self.model, X, raw["predicted_ltv_net_margin"].to_numpy(float))
        F = compute_features(raw)
        out = []
        for vert in ("hotel_loyalty", "subscription_retail"):
            for q in ("PROACTIVE_SAVE", "SURE_THING", "WATCHLIST", "LOST_CAUSE"):
                m = ((raw["vertical"] == vert) & (d["quadrant"] == q) & (raw["ticket_text"].fillna("").str.len() > 0)).to_numpy()
                if not m.any():
                    m = ((raw["vertical"] == vert) & (d["quadrant"] == q)).to_numpy()
                idx = np.flatnonzero(m)
                if not len(idx):
                    continue
                tgt = float(np.median(d["S_decision"].to_numpy()[idx]))
                for i in idx[np.argsort(np.abs(d["S_decision"].to_numpy()[idx] - tgt))][:per_quadrant]:
                    rec = {c: float(F[c].iat[i]) for c in FEATURE_COLS if c not in ("is_hotel", "season_sin", "season_cos", "post_stay_support_sentiment")}
                    rec.update(customer_id=str(raw["customer_id"].iat[i]), vertical=vert, ticket_text=str(raw["ticket_text"].iat[i] or ""),
                               predicted_ltv_net_margin=float(raw["predicted_ltv_net_margin"].iat[i]),
                               season_month=int(raw["season_month"].iat[i]), observed_duration=float(raw["duration"].iat[i]),
                               observed_event=int(raw["event"].iat[i]), expected_quadrant=q)
                    out.append(rec)
        return out

    def trace(self, record: dict[str, Any]) -> dict[str, Any]:
        """Run one customer through every stage of the pipeline and return the intermediate artefacts.

        Stages: inputs -> features -> per-model survival -> guardrail evaluation -> action. Each stage also
        carries the stage-level quality numbers the UI shows next to it.
        """
        self.load_all()
        X, F = self.featurize([record])
        cfg = GuardrailConfig.from_config()
        pltv = float(record.get("predicted_ltv_net_margin", 300.0))
        sent_src = "provided"
        if record.get("post_stay_support_sentiment") is None and record.get("ticket_text"):
            sent_src = self.llm.score_ticket_sentiment(record["ticket_text"])["source"]
        # stage 2: features (display units + standardised z-score)
        beta = self.models["cox_ph"].fitter.params_[X.columns] if "cox_ph" in self.models else pd.Series(0.0, index=X.columns)
        feats = [{"feature": DISPLAY.get(c, c), "value": float(F[c].iat[0]), "z": float(X[c].iat[0]),
                  "risk_contrib": float(X[c].iat[0] * beta[c])} for c in FEATURE_COLS
                 if c not in ("season_sin", "season_cos", "is_hotel")]
        # stage 3: every model's survival at the decision points
        pts = np.array([7.0, 30.0, 90.0, 180.0])
        per_model = []
        for name, m in self.models.items():
            S = np.clip(m.predict_survival_function(X, pts), 0, 1)[0]
            per_model.append({"model": name, **{f"S{int(t)}": float(S[i]) for i, t in enumerate(pts)}})
        s30 = np.array([r["S30"] for r in per_model])
        grid = np.arange(1.0, cfg.tenure_horizon + 1)
        S = np.minimum.accumulate(np.clip(self.model.predict_survival_function(X, grid), 0, 1), axis=1)[0]
        H = self.model.predict_hazard(X, grid)[0]
        risk = float(self.model.predict_risk_score(X)[0])
        pct = float(np.searchsorted(self.risk_ref, risk) / len(self.risk_ref) * 100) if self.risk_ref is not None else float("nan")
        S_t, S_m = float(S[int(cfg.decision_day) - 1]), float(S[int(cfg.margin_horizon) - 1])
        slope = float(self.model.hazard_slope(X, cfg.decision_day)[0])
        # stage 4: guardrail evaluation for every offer
        ev = [{"offer": o.name, "delta_S90": S_m ** o.hazard_multiplier - S_m, "cost": o.cost,
               "cannibalisation": S_t * o.cannibalization} for o in cfg.offers]
        for e in ev:
            e["gross_value"] = e["delta_S90"] * pltv
            e["net_margin"] = e["gross_value"] - e["cost"] - e["cannibalisation"]
            e["passes"] = bool(e["net_margin"] > 0)
        dec = self.recommend([record])[0]
        mult = {o.name: o.hazard_multiplier for o in cfg.offers}.get(dec["recommended_offer"])
        return {
            "features": feats, "sentiment_source": sent_src,
            "per_model": per_model, "model_spread_S30": float(s30.max() - s30.min()), "model_mean_S30": float(s30.mean()),
            "grid": grid.tolist(), "S": S.tolist(), "h": H.tolist(),
            "S_treated": (S ** mult).tolist() if mult else None,
            "risk_percentile": pct, "S_decision": S_t, "S_margin": S_m, "hazard_slope": slope,
            "trigger": {"S_below_tau": bool(S_t < cfg.tau_seg), "hazard_rising": bool(slope > 0), "tau_seg": cfg.tau_seg,
                        "sure_thing": cfg.sure_thing, "lost_cause": cfg.lost_cause},
            "offers": ev, "pltv": pltv, "decision": dec}

    def _sim_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._sim_cache is None:
            self.load()
            raw = pd.read_parquet(self.out / "data" / "test_raw.parquet").reset_index(drop=True)
            self._sim_cache = (self.pre.transform(compute_features(raw)).reset_index(drop=True), raw)
        return self._sim_cache

    def simulate(self, tau_seg: float | None = None, budget: float | None = None,
                 churn_prob_threshold: float | None = None) -> dict[str, Any]:
        X, raw = self._sim_data()
        cfg = GuardrailConfig.from_config(tau_seg=tau_seg)
        res = simulate_policy(self.model, X, raw, cfg, budget=budget, churn_prob_threshold=churn_prob_threshold)
        res.pop("decisions")
        return res

    def metrics(self) -> dict[str, Any]:
        p = self.out / "metrics" / "model_comparison.json"
        if not p.exists():
            raise ModelsNotTrained("metrics not found - run the pipeline first")
        m = json.loads(p.read_text())
        for r in m["models"]:
            r.pop("auc_curve", None)
        g = self.out / "metrics" / "guardrail_simulation.json"
        if g.exists():
            m["guardrail_simulation"] = json.loads(g.read_text())
        return m
