"""Unit + integration tests: censoring math, Cox likelihood, GPU tensors, guardrails, Flask API, LLM fallback."""
from __future__ import annotations

import os

os.environ.setdefault("LOCAL_LLM_BASE_URL", "http://127.0.0.1:9/v1")  # unreachable -> force deterministic fallback

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.synthetic_generator import generate, rmst, true_survival
from src.decision_engine.guardrails import GuardrailConfig, Offer, decide, tenure_extension
from src.features.survival_features import FEATURE_COLS, app_slope, compute_features
from src.models.base import BaseSurvivalModel, baseline_to_survival, breslow_baseline
from src.models.deepsurv_gpu import DeepHitGPU, DeepSurvGPU, cox_nll
from src.utils.llm_client import LocalLLM, lexicon_sentiment


@pytest.fixture(scope="session")
def outputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("outputs")
    os.environ["CHURN_OUTPUT_DIR"] = str(d)
    from src.pipeline.train_and_evaluate import run

    run(n=4000, quick=True, seed=7)
    return d


@pytest.fixture(scope="session")
def client(outputs):
    from api.app import create_app
    from src.pipeline.inference import SurvivalService

    return create_app(SurvivalService(outputs, LocalLLM(base_url="http://127.0.0.1:9/v1"))).test_client()


# ------------------------------------------------------------------ data / censoring
def test_censoring_rate_close_to_target():
    df = generate(6000, seed=1)
    assert abs((1 - df.event.mean()) - 0.32) < 0.02
    assert (df.duration >= 1).all() and df.duration.max() <= 366


def test_ground_truth_survival_monotone_and_treatment_helps():
    df = generate(500, seed=2)
    g = np.arange(1.0, 366)
    S0, S1 = true_survival(df, g, 1.0), true_survival(df, g, 0.8)
    assert (np.diff(S0, axis=1) <= 1e-12).all() and ((S0 >= 0) & (S0 <= 1)).all()
    assert (S1 >= S0 - 1e-12).all() and (rmst(S1, g) >= rmst(S0, g)).all()


def test_feature_formulas():
    df = generate(300, seed=3)
    f = compute_features(df)
    np.testing.assert_allclose(f.ipt_ratio, df.days_since_last_event / df.rolling_mean_ipt)
    np.testing.assert_allclose(f.ipt_acceleration, df.current_ipt - df.previous_ipt)
    np.testing.assert_allclose(f.email_open_velocity_ratio, df.open_rate_30d / (df.open_rate_90d + 1e-4))
    y = np.array([[1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]]) * 2 + 1
    assert app_slope(y)[0] == pytest.approx(2.0)
    assert list(f.columns) == FEATURE_COLS


# ------------------------------------------------------------------ likelihood math
def _ref_cox_nll(lr, t, e):
    s = 0.0
    for i in range(len(t)):
        if e[i]:
            s += lr[i] - np.log(np.exp(lr[t >= t[i]]).sum())
    return -s / e.sum()


def test_cox_partial_likelihood_matches_reference_including_ties():
    t = np.array([1.0, 2, 2, 3, 4, 5]); e = np.array([1, 1, 0, 1, 1, 0]); lr = np.array([.5, .1, -.2, .3, -.4, .9])
    got = cox_nll(torch.tensor(lr)[:, None], torch.tensor(t), torch.tensor(e)).item()
    assert got == pytest.approx(_ref_cox_nll(lr, t, e), rel=1e-6)


def test_cox_nll_decreases_with_correct_risk_ordering():
    t = torch.arange(1, 11, dtype=torch.float32); e = torch.ones(10)
    good = cox_nll((-t)[:, None], t, e); bad = cox_nll(t[:, None], t, e)
    assert good < bad


def test_breslow_baseline_matches_hand_calc():
    t = np.array([1.0, 2.0, 3.0]); e = np.array([1, 1, 0]); lp = np.zeros(3)
    ut, H0 = breslow_baseline(t, e, lp)
    np.testing.assert_allclose(H0, [1 / 3, 1 / 3 + 1 / 2, 1 / 3 + 1 / 2])  # risk sets: 3, 2, (censored at 3)
    S = baseline_to_survival(ut, H0, np.zeros(1), np.array([0.5, 1.0, 2.5]))
    np.testing.assert_allclose(S[0], np.exp(-np.array([0, 1 / 3, 5 / 6])))


# ------------------------------------------------------------------ GPU tensors
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_models_shapes_and_device():
    df = generate(1500, seed=4)
    X = compute_features(df).astype(np.float32)
    X = (X - X.mean()) / (X.std() + 1e-6)
    ds = DeepSurvGPU(epochs=2, batch_size=512).fit(X, df.duration.values, df.event.values)
    assert next(ds.net.parameters()).is_cuda
    S = ds.predict_survival_function(X.iloc[:10], np.array([7.0, 30, 90]))
    assert S.shape == (10, 3) and ((S >= 0) & (S <= 1)).all()
    dh = DeepHitGPU(epochs=2, batch_size=512).fit(X, df.duration.values, df.event.values)
    S2 = dh.predict_survival_function(X.iloc[:10], np.arange(1.0, 181))
    assert S2.shape == (10, 180) and (np.diff(S2, axis=1) <= 1e-6).all()
    assert ds.predict_hazard(X.iloc[:5], np.array([7.0, 30])).shape == (5, 2)


# ------------------------------------------------------------------ guardrails
class _FakeModel(BaseSurvivalModel):
    """Weibull-like model with per-row scale for deterministic guardrail tests."""
    name = "fake"

    def __init__(self, lam, k): self.lam, self.k = np.asarray(lam, float), np.asarray(k, float)
    def fit(self, *a, **k): return self
    def predict_risk_score(self, X): return self.lam
    def predict_survival_function(self, X, times):
        return np.exp(-(np.asarray(times)[None, :] * self.lam[:, None]) ** self.k[:, None])


def _decide(lam, k, pltv):
    X = pd.DataFrame({"a": np.zeros(len(lam))})
    return decide(_FakeModel(lam, k), X, np.asarray(pltv, float), GuardrailConfig.from_config())


def test_guardrail_quadrants_and_economics():
    # S(30)=exp(-(30*lam)^k)
    lam = [0.001, 0.0146, 0.0263, 0.1, 0.1]   # S30 ~0.97, 0.75, 0.50, 0.005 (low ltv), 0.005 (high ltv but unprofitable)
    k = [1.5] * 5
    d = _decide(lam, k, [500, 500, 800, 5, 800])
    assert d.quadrant.iloc[0] == "SURE_THING" and d.offer.iloc[0] == "NONE"
    assert d.quadrant.iloc[1] == "WATCHLIST" and d.incentive_cost.iloc[1] == 0
    assert d.quadrant.iloc[2] == "PROACTIVE_SAVE" and d.net_margin_delta.iloc[2] > 0 and d.expected_tenure_lift_days.iloc[2] > 0
    assert d.quadrant.iloc[3] == "LOST_CAUSE" and d.incentive_cost.iloc[3] == 0
    assert d.quadrant.iloc[4] == "LOST_CAUSE"


def test_guardrail_requires_positive_hazard_acceleration():
    d = _decide([0.0263, 0.0263], [1.5, 0.7], [800, 800])  # increasing vs decreasing hazard, same ~S30
    assert d.quadrant.iloc[0] == "PROACTIVE_SAVE" and d.quadrant.iloc[1] != "PROACTIVE_SAVE"


def test_net_margin_rule_blocks_unprofitable_offer():
    d = _decide([0.0263], [1.5], [3.0])  # pLTV below incentive cost -> no profitable offer
    assert d.quadrant.iloc[0] != "PROACTIVE_SAVE" and d.net_margin_delta.iloc[0] == 0


def test_every_selected_offer_satisfies_inequality():
    rng = np.random.default_rng(0)
    n = 400
    lam, k, pltv = rng.uniform(0.002, 0.03, n), rng.uniform(0.9, 2, n), rng.uniform(5, 1500, n)
    cfg = GuardrailConfig.from_config()
    d = decide(_FakeModel(lam, k), pd.DataFrame({"a": np.zeros(n)}), pltv, cfg)
    sv = d[d.quadrant == "PROACTIVE_SAVE"]
    assert len(sv) > 0
    assert (sv.delta_S_margin * pltv[sv.index] > sv.incentive_cost + sv.cannibalization_cost).all()
    assert (sv.S_decision < cfg.tau_seg).all() and (sv.hazard_slope > 0).all()
    assert set(d.quadrant) <= {"PROACTIVE_SAVE", "SURE_THING", "WATCHLIST", "LOST_CAUSE"}


def test_tenure_extension_zero_for_no_effect_and_positive_for_effect():
    g = np.arange(1.0, 366)
    S = np.exp(-g[None, :] / 100)
    assert tenure_extension(S, g, 1.0)[0] == pytest.approx(0, abs=1e-9)
    assert tenure_extension(S, g, 0.8)[0] > 0


# ------------------------------------------------------------------ pipeline artifacts
def test_pipeline_artifacts_and_metrics(outputs):
    for sub in ("data", "models", "plots", "feature_visualizations", "metrics", "logs"):
        assert (outputs / sub).is_dir()
    import json

    m = json.loads((outputs / "metrics" / "model_comparison.json").read_text())
    names = {r["model"] for r in m["models"]}
    assert {"cox_ph", "rsf", "xgb_cox", "xgb_aft", "deepsurv", "deephit", "ensemble"} <= names
    assert all(r["c_index_uno"] > 0.6 for r in m["models"] if r["model"] != "deephit") 
    assert (outputs / "plots" / "km_by_vertical.png").exists() and (outputs / "metrics" / "pareto_frontier.csv").exists()


# ------------------------------------------------------------------ Flask API
CUSTOMER = {"ipt_ratio": 2.4, "ipt_acceleration": 12, "email_open_velocity_ratio": 0.3, "points_redemption_dormancy_days": 150,
            "ticket_text": "Terrible, unresolved complaint", "unresolved_ticket_flag": 1, "predicted_ltv_net_margin": 700}


def test_api_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and "gpu" in j and j["llm"]["fallback_active"] is True


def test_api_predict_single_and_batch(client):
    r = client.post("/api/v1/predict/survival", json={"customer": CUSTOMER})
    assert r.status_code == 200
    p = r.get_json()["predictions"][0]
    s = [p["survival"][str(t)] for t in (7, 14, 30, 60, 90, 180)]
    assert s == sorted(s, reverse=True) and all(0 <= x <= 1 for x in s) and 0 <= p["risk_percentile"] <= 100
    assert set(p["hazard"]) == {"7", "14", "30", "60", "90", "180"}
    rb = client.post("/api/v1/predict/survival", json={"customers": [CUSTOMER, {"ipt_ratio": 0.5}]})
    assert rb.get_json()["count"] == 2


def test_api_recommend_returns_copy_with_fallback(client):
    r = client.post("/api/v1/decision/recommend", json={"customer": CUSTOMER})
    assert r.status_code == 200
    rec = r.get_json()["recommendations"][0]
    assert rec["quadrant"] in {"PROACTIVE_SAVE", "SURE_THING", "WATCHLIST", "LOST_CAUSE"}
    assert rec["copy_source"] == "fallback" and len(rec["outreach_copy"]) > 20
    assert {"recommended_offer", "expected_tenure_lift_days", "net_margin_delta"} <= set(rec)


def test_api_validation_errors(client):
    assert client.post("/api/v1/predict/survival", json={"customer": {"ipt_ratio": -3}}).status_code == 422
    assert client.post("/api/v1/predict/survival", json={}).status_code == 422
    assert client.post("/api/v1/predict/survival", data="not json").status_code == 422
    assert client.post("/api/v1/simulate/policy", json={"tau_seg": 5}).status_code == 422


def test_api_simulate_and_metrics_and_docs(client):
    r = client.post("/api/v1/simulate/policy", json={"tau_seg": 0.6, "budget": 5000})
    j = r.get_json()
    assert r.status_code == 200 and j["survival_policy"]["spend"] <= 5000 + 1e-6
    assert client.post("/api/v1/simulate/policy", json={}).status_code == 200
    m = client.get("/api/v1/metrics").get_json()
    assert m["best_model"] and all("c_index_uno" in x for x in m["models"])
    assert client.get("/apidocs/").status_code == 200
    assert "/api/v1/decision/recommend" in client.get("/apispec_1.json").get_json()["paths"]


# ------------------------------------------------------------------ LLM fallback
def test_llm_offline_fallbacks_are_deterministic():
    llm = LocalLLM(base_url="http://127.0.0.1:9/v1")
    assert llm.is_available() is False
    a = llm.score_ticket_sentiment("terrible rude dirty room")
    assert a["source"] == "fallback" and a["sentiment"] < 0 and lexicon_sentiment("great friendly stay") > 0
    c1 = llm.generate_offer_copy({"quadrant": "PROACTIVE_SAVE", "offer": "500 Bonus Points", "vertical": "hotel_loyalty", "drivers": ["x"]})
    c2 = llm.generate_offer_copy({"quadrant": "PROACTIVE_SAVE", "offer": "500 Bonus Points", "vertical": "hotel_loyalty", "drivers": ["x"]})
    assert c1 == c2 and "500 Bonus Points" in c1["text"]
    assert llm.executive_narrative({"n_save": 10})["source"] == "fallback"


def test_flow_trace_covers_all_stages_and_quadrants(outputs):
    from src.pipeline.inference import SurvivalService

    svc = SurvivalService(outputs, LocalLLM(base_url="http://127.0.0.1:9/v1"))
    ex = svc.flow_examples()
    assert {e["vertical"] for e in ex} == {"hotel_loyalty", "subscription_retail"}
    assert sum(e["vertical"] == "hotel_loyalty" for e in ex) >= 2 and sum(e["vertical"] != "hotel_loyalty" for e in ex) >= 2
    t = svc.trace(ex[0])
    for k in ("features", "per_model", "S", "h", "offers", "decision", "risk_percentile", "model_spread_S30"):
        assert k in t
    assert len(t["per_model"]) >= 2 and 0 <= t["S_decision"] <= 1
