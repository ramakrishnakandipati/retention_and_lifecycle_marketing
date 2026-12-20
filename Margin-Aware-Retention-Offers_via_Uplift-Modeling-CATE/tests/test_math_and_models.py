"""Pytest suite: data/leakage, CATE recovery, DragonNet CUDA fwd/bwd, guardrails, math, API contracts.

Requires `python -m src.data.synthetic_generator && python -m src.data.feature_engineering &&
python -m src.models.trainer` (run_e2e.sh does this). Runs on CPU too (CUDA tests are skipped).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.feature_engineering import FEATURES
from src.evaluation import uplift_metrics as um
from src.models.dragonnet_cuda import DragonNetEnsemble, DragonNetModule, dragonnet_loss
from src.policy import guardrails as gr
from src.policy.llm_copywriter import regex_audit, generate_copy
from src.policy.service import PERSONAS
from src.utils.config import load_config, output_dir
from src.utils.math_formulas import FORMULAS

CFG = load_config()
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture(scope="module")
def frames():
    raw = pd.read_parquet(output_dir("data") / "raw_customers.parquet")
    feats = pd.read_parquet(output_dir("data") / "customers.parquet")
    truth = pd.read_parquet(output_dir("data") / "ground_truth.parquet")
    return raw, feats, truth


# ------------------------------------------------------------------ data
def test_archetype_mix_and_tau_ranges(frames):
    _, _, t = frames
    assert len(t) == CFG["data"]["n_customers"]
    mix = t.archetype.value_counts(normalize=True)
    for a, p in CFG["data"]["archetype_mix"].items():
        assert abs(mix[a] - p) < 0.015
    g = t.groupby("archetype").tau_r_true
    assert g.min()["persuadable"] >= 0.18 - 1e-6 and g.max()["persuadable"] <= 0.35 + 1e-6
    assert g.min()["sleeping_dog"] >= -0.15 - 1e-6 and g.max()["sleeping_dog"] <= -0.05 + 1e-6
    assert t[t.archetype == "sure_thing"].p0_true.min() > 0.80
    assert t[t.archetype == "sure_thing"].tau_margin_true.max() < 0          # cannibalization
    assert abs(g.mean()["sure_thing"]) < 0.03 and abs(g.mean()["lost_cause"]) < 0.03


def test_confounded_observational_vs_randomized_rct(frames):
    raw, _, t = frames
    d = raw.merge(t, on="customer_id")
    assert abs(d.is_rct.mean() - 0.20) < 0.01
    obs, rct = d[d.is_rct == 0], d[d.is_rct == 1]
    naive = obs[obs.treatment == 1].renewed.mean() - obs[obs.treatment == 0].renewed.mean()
    assert naive < 0 < obs.tau_r_true.mean()                                   # sign flip = confounding
    assert abs(rct[rct.treatment == 1].p0_true.mean() - rct[rct.treatment == 0].p0_true.mean()) < 0.02


def test_no_ground_truth_leakage(frames):
    raw, feats, _ = frames
    banned = {"archetype", "p0_true", "p1_true", "tau_r_true", "tau_margin_true", "propensity_true"}
    assert not banned & set(raw.columns) and not banned & set(feats.columns)
    assert not banned & set(FEATURES)
    import inspect, src.models.trainer as tr
    fit_src = inspect.getsource(tr.fit_one) + inspect.getsource(tr.Nuisance)
    assert "truth" not in fit_src and "_true" not in fit_src


# ------------------------------------------------------------------ math
def test_expected_net_lift_equals_margin_cate():
    rng = np.random.default_rng(0)
    tau, p0, M, C = rng.uniform(-.1, .4, 500), rng.uniform(.05, .95, 500), rng.uniform(20, 80, 500), rng.uniform(5, 30, 500)
    assert np.allclose(gr.expected_net_lift(tau, p0, M, C), gr.net_margin_cate(tau, p0, M, C))


def test_sure_thing_cannibalization_penalised_on_all_redeemers():
    # tiny positive tau_R but 95% baseline renewers: discount cost dominates
    assert gr.expected_net_lift(0.02, 0.95, 40.0, 20.0) < 0
    # persuadable with large effect and high margin is profitable
    assert gr.expected_net_lift(0.30, 0.35, 70.0, 24.0) > 0


def test_formulas_registry_complete():
    assert {"cate_margin", "expected_net_lift", "dragonnet_loss", "dr_ope", "activation_rule", "dml_orthogonalization"} <= set(FORMULAS)
    assert all(v["latex"] and v["text"] for v in FORMULAS.values())


def test_qini_and_dr_ope_on_known_effect():
    rng = np.random.default_rng(1)
    n = 40000
    x = rng.normal(size=n)
    t = rng.integers(0, 2, n)
    tau = np.where(x > 0, 1.0, -1.0)
    y = tau * t + rng.normal(0, 1, n)
    good = um.qini_coefficient(um.uplift_curves(tau, y, t))
    rand = um.qini_coefficient(um.uplift_curves(rng.normal(size=n), y, t))
    assert good > rand and good > 0
    mu0, mu1 = np.zeros(n), np.zeros(n)
    e = np.full(n, 0.5)
    v_opt = um.dr_scores((tau > 0).astype(float), y, t, e, mu0, mu1).mean()
    v_none = um.dr_scores(np.zeros(n), y, t, e, mu0, mu1).mean()
    assert abs(v_opt - 0.5) < 0.1 and abs(v_none) < 0.05                       # E[y|pi*]=0.5 (half treated, tau=+1)
    m, lo, hi = um.bootstrap_ci(um.dr_scores(np.ones(n), y, t, e, mu0, mu1), 300)
    assert lo < m < hi


# ------------------------------------------------------------------ models
@cuda
def test_dragonnet_cuda_forward_backward():
    m = DragonNetModule(10).cuda()
    x = torch.randn(64, 10, device="cuda")
    y = torch.randint(0, 2, (64,), device="cuda").float()
    t = torch.randint(0, 2, (64,), device="cuda").float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q0, q1, g, eps = m(x)
    loss, parts = dragonnet_loss(q0, q1, g, eps, y, t, 1.0, 1.0)
    loss.backward()
    assert next(m.parameters()).is_cuda and torch.isfinite(loss)
    assert m.epsilon.grad is not None and m.epsilon.grad.abs().item() > 0      # epsilon is learned
    assert all(p.grad is not None for p in m.rep.parameters())


def test_dragonnet_recovers_synthetic_cate():
    rng = np.random.default_rng(3)
    n = 6000
    X = rng.normal(size=(n, 4))
    e = 1 / (1 + np.exp(-X[:, 0]))                       # confounded
    t = (rng.random(n) < e).astype(float)
    tau = 0.3 * (X[:, 1] > 0) - 0.1
    p0 = 1 / (1 + np.exp(-(0.3 * X[:, 0])))
    y = (rng.random(n) < np.clip(p0 + t * tau, 0.01, 0.99)).astype(float)
    c = {**CFG["models"]["dragonnet"], "ensemble_size": 2, "epochs": 40, "mc_passes": 4}
    m = DragonNetEnsemble(c).fit(X[:5000], y[:5000], t[:5000], X[5000:], y[5000:], t[5000:])
    pred = m.predict(X[5000:])
    assert np.corrcoef(pred["tau"], tau[5000:])[0, 1] > 0.8
    assert (pred["tau_std"] > 0).all()


def test_trained_models_recover_cate_and_beat_random():
    mc = json.loads((output_dir("metrics") / "model_comparison.json").read_text())
    assert set(mc["models"]) >= {"DragonNet", "CausalForestDML", "X-Learner", "DR-Learner"}
    for name, m in mc["models"].items():
        t = m["test"]
        assert t["tau_r_corr_truth"] > 0.75, name
        assert t["qini_margin"] > 0, f"{name} no better than random targeting"
    best = mc["models"][mc["best_model"]]["test"]["policies"]
    byname = {p["policy"]: p for p in best}
    pi = byname["Margin-Aware Guardrailed (pi*)"]
    assert pi["dr_lift_per_customer"] > byname["Blanket Discount (Treat All)"]["dr_lift_per_customer"]
    assert pi["dr_lift_per_customer"] > byname["Naive Uplift (tau_R>0)"]["dr_lift_per_customer"]
    assert pi["cannibalized_margin"] < byname["Blanket Discount (Treat All)"]["cannibalized_margin"]


# ------------------------------------------------------------------ guardrails
def _dec(tau, std, p0, M, G, disc=0.2, **over):
    g = gr.GuardrailConfig.from_config(CFG, ghost_holdout_pct=over.pop("ghost", 0.0), **over)
    return gr.apply_guardrails(["a"] * 1 if np.isscalar(tau) else [f"c{i}" for i in range(len(tau))],
                               np.atleast_1d(tau), np.atleast_1d(std), np.atleast_1d(p0), np.atleast_1d(M), np.atleast_1d(G), disc, g)


def test_guardrail_truth_table():
    ids = ["P", "S", "L", "D", "UNSURE", "LOWMARGIN"]
    g = gr.GuardrailConfig.from_config(CFG, ghost_holdout_pct=0.0)
    d = gr.apply_guardrails(ids, [.30, .01, .02, -.12, .30, .30], [.02, .02, .02, .02, .20, .02], [.35, .95, .10, .50, .35, .35],
                            [70, 40, 30, 35, 70, 28], [120, 100, 100, 100, 120, 100], 0.20, g).set_index("customer_id")
    assert d.loc["P", "quadrant"] == "Persuadable" and d.loc["P", "action"] == "SEND_OFFER"
    assert d.loc["S", "quadrant"] == "Sure Thing" and d.loc["S", "action"] == "SUPPRESS" and "SURE_THING_CANNIBALIZATION" in d.loc["S", "reasons"]
    assert d.loc["L", "quadrant"] == "Lost Cause" and d.loc["L", "action"] == "SUPPRESS"
    assert d.loc["D", "quadrant"] == "Sleeping Dog" and d.loc["D", "action"] == "SUPPRESS"
    assert d.loc["UNSURE", "action"] == "SUPPRESS" and "LCB_BELOW_THRESHOLD" in d.loc["UNSURE", "reasons"]   # positive mean, wide CI
    assert d.loc["LOWMARGIN", "action"] == "SUPPRESS" and "MARGIN_FLOOR_BREACH" in d.loc["LOWMARGIN", "reasons"]


def test_margin_floor_is_configurable_and_monotone():
    sends = [int(_dec(.30, .02, .35, 70, 120, margin_floor=f).action.iloc[0] == "SEND_OFFER") for f in (0.0, 0.15, 0.30, 0.45)]
    assert sends == sorted(sends, reverse=True) and sends[0] == 1 and sends[-1] == 0


def test_ghost_holdout_deterministic_rate_and_audit(tmp_path, monkeypatch):
    ids = [f"C{i:06d}" for i in range(20000)]
    a = [gr.is_ghost(i, 0.05, "salt") for i in ids]
    assert a == [gr.is_ghost(i, 0.05, "salt") for i in ids]                  # deterministic
    assert abs(np.mean(a) - 0.05) < 0.006
    assert a != [gr.is_ghost(i, 0.05, "other") for i in ids]                # salt matters
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    g = gr.GuardrailConfig.from_config(CFG, ghost_holdout_pct=0.5)
    d = gr.apply_guardrails(ids[:400], np.full(400, .3), np.full(400, .02), np.full(400, .35), np.full(400, 70.), np.full(400, 120.), .2, g, audit=True)
    gh = d[d.is_ghost_holdout]
    assert len(gh) > 100 and (gh.action == "SUPPRESS").all() and gh.reasons.str.contains("GHOST_HOLDOUT").all()
    lines = (tmp_path / "logs" / "holdout_audit.jsonl").read_text().strip().splitlines()
    assert len(lines) == len(gh) and json.loads(lines[0])["event"] == "GHOST_HOLDOUT_SUPPRESSED"


def test_llm_compliance_regex_blocks_hallucinated_offers():
    assert regex_audit("Enjoy 20% off your renewal", "discount", 0.20)["passed"]
    assert not regex_audit("Enjoy 30% off today!", "discount", 0.20)["passed"]
    assert not regex_audit("Get 20% off plus 500 bonus points", "discount", 0.20)["passed"]
    assert regex_audit("Enjoy 500 bonus loyalty points", "points", 500)["passed"]
    assert not regex_audit("Enjoy 900 bonus loyalty points", "points", 500)["passed"]


def test_copy_generation_never_fails_and_is_compliant(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:9/v1")        # unreachable -> template fallback
    monkeypatch.setenv("LOCAL_LLM_TIMEOUT_S", "1")
    r = generate_copy(PERSONAS["Persuadable"], "discount", 0.20)
    assert r["source"].startswith("template") and r["audit"]["passed"] and "20% off" in r["copy"]


# ------------------------------------------------------------------ API contracts
@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    return create_app().test_client()


def test_api_health_and_methodology(client):
    h = client.get("/health").json
    assert h["status"] == "ok" and "name" in h["gpu"] and "online" in h["llm"] and h["model"]["best_model"]
    m = client.get("/api/v1/methodology").json
    assert "expected_net_lift" in m["formulas"] and m["formulas"]["dr_ope"]["latex"] and "margin_floor" in m["active_guardrails"]
    assert {"Ignorability (unconfoundedness)", "Positivity (overlap)", "SUTVA"} <= set(m["assumptions"])


def test_api_score_single_personas(client):
    exp = {"Persuadable": "SEND_OFFER", "Sure Thing": "SUPPRESS", "Lost Cause": "SUPPRESS", "Sleeping Dog": "SUPPRESS"}
    for name, action in exp.items():
        r = client.post("/api/v1/score/single", json={"customer": {**PERSONAS[name], "customer_id": name}, "ghost_holdout_pct": 0})
        assert r.status_code == 200, r.json
        j = r.json
        assert j["quadrant"] == name and j["action"] == action
        assert j["tau_margin_ci95"][0] <= j["tau_margin"] <= j["tau_margin_ci95"][1] and {"reasons", "guardrails"} <= set(j)


def test_api_validation_errors(client):
    bad = {**PERSONAS["Persuadable"], "return_rate": 5}
    assert client.post("/api/v1/score/single", json={"customer": bad}).status_code == 400
    assert client.post("/api/v1/score/single", json={"customer": {"price_elasticity_idx": 1}}).status_code == 400
    assert client.post("/api/v1/score/batch", json={"customers": []}).status_code == 400
    assert client.post("/api/v1/policy/simulate", json={"discount": 0.9}).status_code == 400
    assert client.post("/api/v1/score/single", data="not json", content_type="text/plain").status_code == 400
    assert client.get("/nope").status_code == 404


def test_api_batch_and_simulate(client):
    cs = [{**PERSONAS[k], "customer_id": k} for k in PERSONAS]
    r = client.post("/api/v1/score/batch", json={"customers": cs, "ghost_holdout_pct": 0}).json
    s = r["summary"]
    assert s["n_customers"] == 4 and s["offers_sent"] == 1 and s["suppressed"] == 3 and s["total_incremental_net_margin"] > 0
    assert s["cannibalization_saved"] > 0 and sum(s["suppression_breakdown"].values()) >= 3
    sim = client.post("/api/v1/policy/simulate", json={"discount": 0.10, "lcb_alpha": 0.05, "margin_floor": 0.15}).json
    ma, bl = sim["policies"]["margin_aware"], sim["policies"]["blanket"]
    assert ma["incremental_net_margin"] > bl["incremental_net_margin"] and sim["cannibalization_saved_vs_blanket"] > 0
    # stricter margin floor can only shrink the treated set
    strict = client.post("/api/v1/policy/simulate", json={"discount": 0.10, "margin_floor": 0.35}).json["policies"]["margin_aware"]
    assert strict["treat_rate"] <= ma["treat_rate"] + 1e-9


def test_swagger_ui_served(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").json
    assert {"/health", "/api/v1/score/single", "/api/v1/score/batch", "/api/v1/policy/simulate", "/api/v1/methodology"} <= set(spec["paths"])
