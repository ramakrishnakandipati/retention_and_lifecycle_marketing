"""Flask endpoint / schema tests and verification that every mandated outputs/ artifact is populated and valid."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.app import app  # noqa: E402
from src.pipeline.inference_engine import get_engine  # noqa: E402
from src.utils.output_manager import EXPECTED_ARTIFACTS, get_output_manager  # noqa: E402

om = get_output_manager()
BODY = {"user_id": "t1", "days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "touches_last_7d": 1,
        "unopened_streak": 1, "sms_opt_in": True, "local_hour": 9, "seasonality_delta_days": 10, "preferred_channel": "email"}


@pytest.fixture(scope="module")
def client():
    return app.test_client()


@pytest.fixture()
def restore_models():
    """Feedback checkpoints weights: snapshot and restore so tests leave trained artifacts untouched."""
    snap = {n: (om.path("models", n).read_bytes()) for n in ("linear_thompson_gpu.pt", "neural_thompson_gpu.pt")}
    yield
    for n, b in snap.items():
        om.path("models", n).write_bytes(b)
    get_engine().reload()


def test_health(client):
    r = client.get("/health")
    j = r.get_json()
    assert r.status_code == 200 and j["status"] == "ok"
    for k in ("gpu", "models", "llm", "policies"):
        assert k in j
    assert "linear_thompson_gpu.pt" in j["models"] and "reachable" in j["llm"]


@pytest.mark.parametrize("policy", ["linear_ts", "neural_ts", "cql"])
def test_decide_schema_and_sla(client, policy):
    client.post("/api/v1/decide", json={**BODY, "policy": policy})          # warm
    r = client.post("/api/v1/decide", json={**BODY, "policy": policy})
    j = r.get_json()
    assert r.status_code == 200
    for k in ("selected_arm", "masked_arms", "propensity", "expected_net_reward", "latency_ms", "arm_id", "n_allowed_arms"):
        assert k in j
    assert set(j["selected_arm"]) >= {"channel", "offer_tier", "theme", "window"}
    assert 0.01 <= j["propensity"] <= 1.0
    assert j["latency_ms"] < 25, f"{policy} latency {j['latency_ms']} ms"
    masked_ids = {m["arm_id"] for m in j["masked_arms"]}
    assert j["arm_id"] not in masked_ids and all(m["reasons"] for m in j["masked_arms"])


def test_decide_respects_guardrails(client):
    j = client.post("/api/v1/decide", json={**BODY, "sms_opt_in": False, "push_opt_in": False, "email_opt_in": False}).get_json()
    assert j["is_holdout"] and j["selected_arm"]["label"] == "No-Touch Holdout"
    j = client.post("/api/v1/decide", json={**BODY, "sms_opt_in": False, "touches_last_7d": 3}).get_json()
    assert j["selected_arm"]["channel"] != "sms"
    reasons = {r for m in j["masked_arms"] for r in m["reasons"]}
    assert {"opt_in", "frequency_cap"} <= reasons


@pytest.mark.parametrize("bad", [{"days_dormant": -1}, {"historical_ltv": 500}, {**BODY, "gross_margin_rate": 1.7}, {**BODY, "policy": "nope"}])
def test_validation_errors(client, bad):
    r = client.post("/api/v1/decide", json=bad)
    assert r.status_code == 422 and r.get_json()["error"] == "validation_error"


def test_feedback_updates_posterior_and_checkpoints(client, restore_models):
    d = client.post("/api/v1/decide", json={**BODY, "policy": "linear_ts", "user_id": "fb-user"}).get_json()
    eng = get_engine()
    n0, th0 = eng.lin.n_updates, eng.lin.theta.clone()
    before = om.path("models", "linear_thompson_gpu.pt").stat().st_mtime_ns
    r = client.post("/api/v1/feedback", json={"user_id": "fb-user", "arm_id": d["arm_id"], "converted": True, "gross_margin": 55, "clicked": True})
    j = r.get_json()
    assert r.status_code == 200 and eng.lin.n_updates == n0 + 1 and j["reward"] > 0
    assert not (eng.lin.theta == th0).all()
    assert om.path("models", "linear_thompson_gpu.pt").stat().st_mtime_ns >= before
    assert client.post("/api/v1/feedback", json={"user_id": "never-seen", "arm_id": 3}).status_code == 404


def test_feedback_reward_formula():
    eng = get_engine()
    c = eng.to_ctx({**BODY, "order_value": 100})
    arm = eng.reg.arm_id("email", "tier2", "content", "morning")      # 10% off -> offer cost 10, channel cost 0.5
    r = eng.reward_from_event(c, arm, True, 40.0, False, True)
    assert r == pytest.approx(40 - 10 - 0.5)
    r = eng.reward_from_event(c, arm, False, 0.0, True, False)        # opt-out: -lambda * 0.5 * LTV
    assert r == pytest.approx(-0.15 * 0.5 * 600)
    assert eng.reward_from_event(c, arm, False, 0, False, True) == pytest.approx(0.5)


def test_evaluate_ope(client):
    r = client.post("/api/v1/evaluate_ope", json={"policies": ["heuristic", "linear_ts"], "n_bootstrap": 100, "max_rows": 6000})
    j = r.get_json()
    assert r.status_code == 200
    for name, v in j["policies"].items():
        for e in ("IPS", "SNIPS", "DM", "DR"):
            assert v[e]["ci_low"] <= v[e]["estimate"] <= v[e]["ci_high"] or e == "DM"
    assert om.path("metrics", "ope_evaluation_api.json").exists()


def test_generate_copy_and_llm_log(client):
    r = client.post("/api/v1/generate_copy", json=BODY)
    j = r.get_json()
    assert r.status_code == 200 and j["creative"]["source"] in ("qwen3-vl-30b-a3b-instruct", "template", "none")
    assert j["rationale"]["text"]
    lines = om.path("logs", "llm_generation.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert lines and "task" in json.loads(lines[-1])


def test_audit_log_written(client):
    client.post("/api/v1/decide", json=BODY)
    last = json.loads(om.path("logs", "api_requests.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
    assert last["path"] == "/api/v1/decide" and last["status"] == 200 and "latency_ms" in last


def test_swagger_docs(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec.json").get_json()
    assert {"/health", "/api/v1/decide", "/api/v1/feedback", "/api/v1/evaluate_ope", "/api/v1/generate_copy"} <= set(spec["paths"])


# ----------------------------------------------------------------------------- outputs/ artifact validity
def _check(cat: str, name: str) -> None:
    p = om.path(cat, name)
    assert p.exists(), f"missing {cat}/{name}"
    assert p.stat().st_size > 0, f"empty {cat}/{name}"
    if name.endswith(".png"):
        from PIL import Image
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            if cat != "screenshots":
                assert round(im.info.get("dpi", (0, 0))[0]) >= 299, f"{name} dpi {im.info.get('dpi')}"
    elif name.endswith(".json"):
        json.loads(p.read_text(encoding="utf-8"))
    elif name.endswith(".jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                json.loads(line)
    elif name.endswith(".csv"):
        import pandas as pd
        assert len(pd.read_csv(p)) > 0
    elif name.endswith(".pt"):
        import torch
        assert torch.load(p, map_location="cpu", weights_only=False)
    elif name.endswith(".joblib"):
        import joblib
        assert joblib.load(p).x_mean is not None


@pytest.mark.parametrize("cat", [c for c in EXPECTED_ARTIFACTS if c != "screenshots"])
def test_outputs_populated_and_valid(cat):
    for name in EXPECTED_ARTIFACTS[cat]:
        _check(cat, name)


def test_xgboost_models_load_and_predict():
    import numpy as np
    import xgboost as xgb
    r = xgb.XGBRegressor(); r.load_model(om.path("models", "xgb_reward_nuisance.json"))
    assert r.predict(np.zeros((2, r.n_features_in_), dtype=np.float32)).shape == (2,)
    c = xgb.XGBClassifier(); c.load_model(om.path("models", "xgb_propensity_model.json"))
    assert c.predict_proba(np.zeros((2, c.n_features_in_), dtype=np.float32)).shape[0] == 2
    assert json.loads(om.path("models", "xgb_reward_nuisance.json").read_text(encoding="utf-8"))["learner"]


def test_metrics_content():
    ope = json.loads(om.path("metrics", "ope_evaluation_summary.json").read_text(encoding="utf-8"))
    for v in ope["policies"].values():
        for e in ("IPS", "SNIPS", "DM", "DR"):
            assert {"estimate", "ci_low", "ci_high"} <= set(v[e])
    audit = json.loads(om.path("metrics", "guardrail_audit_stats.json").read_text(encoding="utf-8"))
    for pol, v in audit["selected_arm_violations"].items():
        if pol != "Batch-and-Blast":
            assert v["violation_rate"] == 0.0, pol                       # masked policies never violate a guardrail
    lat = json.loads(om.path("metrics", "inference_latency_bench.json").read_text(encoding="utf-8"))
    assert lat["sla_pass_gpu"] is True
    import pandas as pd
    k = pd.read_csv(om.path("metrics", "policy_kpi_comparison.csv")).set_index("policy")
    assert k.loc["Batch-and-Blast", "optout_rate"] > k.loc["Neural-TS (GPU)", "optout_rate"]
    assert k.loc["Neural-TS (GPU)", "net_reward_per_user"] > k.loc["Batch-and-Blast", "net_reward_per_user"]


def test_manifest_indexes_artifacts():
    m = json.loads((om.root / "manifest.json").read_text(encoding="utf-8"))
    assert "models/linear_thompson_gpu.pt" in m["artifacts"] and "plots/ope_policy_comparison_ci.png" in m["artifacts"]
    assert shutil.which("python") is not None


def test_end_to_end_flow_report_complete():
    """Every stage carries metrics and at least two worked examples; the scorecard and KPI table are populated."""
    import json
    flow = json.loads(get_output_manager().path("metrics", "end_to_end_flow.json").read_text(encoding="utf-8"))
    assert len(flow["stages"]) == 9
    for s in flow["stages"]:
        assert len(s["metrics"]) >= 3, s["id"]
        assert len(s["examples"]) >= 2, s["id"]
        for ex in s["examples"]:
            assert ex["rows"] and all(len(r) == len(ex["columns"]) for r in ex["rows"]), (s["id"], ex["title"])
    assert len(flow["overall"]["scorecard"]["rows"]) >= 6 and len(flow["overall"]["kpi_table"]["rows"]) >= 7
    assert len(flow["customers"]) == 3
