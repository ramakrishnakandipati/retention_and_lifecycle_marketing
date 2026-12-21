import pytest

from api.app import create_app
from src.utils.llm_client import LocalQwenClient


@pytest.fixture(scope="module")
def client(artifacts):
    from src.inference import Predictor
    # unreachable port => forces deterministic template fallback regardless of local LLM state
    p = Predictor(llm=LocalQwenClient(base_url="http://127.0.0.1:9", timeout=1, retries=0))
    return create_app(p).test_client()


REQ = {"domain": "ecommerce", "actual_hours": 120, "issue_reported": 1,
       "events": [{"action": "track_delivery", "hours_since_t0": 2}, {"action": "contact_support", "hours_since_t0": 4}]}


def test_health(client):
    j = client.get("/api/v1/health").get_json()
    assert j["status"] == "ok" and "gpu" in j and j["models"]["version"] and j["llm"]["online"] is False


def test_predict_single(client):
    r = client.post("/api/v1/predict", json={**REQ, "with_message": True})
    j = r.get_json()
    assert r.status_code == 200 and "X-Latency-ms" in r.headers
    assert 0 <= j["propensity_60d"] <= 1 and j["guardrail_cohort"] and j["action"]
    assert "markov_ll_1st" in j and "positive" in j["drivers"] and "negative" in j["drivers"]
    assert j["message"]["source"] == "template" and j["message"]["text"]


def test_friction_lowers_propensity(client):
    good = client.post("/api/v1/predict", json={"domain": "ecommerce", "actual_hours": 70}).get_json()
    bad = client.post("/api/v1/predict", json={"domain": "ecommerce", "actual_hours": 160, "issue_reported": 1}).get_json()
    assert bad["friction_index"] > good["friction_index"]
    assert bad["propensity_60d"] < good["propensity_60d"]


def test_validation_errors(client):
    assert client.post("/api/v1/predict", json={"domain": "mars"}).status_code == 422
    assert client.post("/api/v1/predict", json={"domain": "ecommerce", "events": [{"action": "nope"}]}).status_code == 400
    assert client.post("/api/v1/predict", data="x", content_type="text/plain").status_code == 400
    assert client.get("/api/v1/missing").status_code == 404


def test_batch(client):
    r = client.post("/api/v1/predict/batch", json={"customers": [REQ, {"domain": "hospitality"}] * 50})
    j = r.get_json()
    assert r.status_code == 200 and j["summary"]["n"] == 100 and len(j["results"]) == 100
    assert sum(j["summary"]["action_counts"].values()) == 100


def test_generate_journey_fallback(client):
    j = client.post("/api/v1/generate-journey", json={"domain": "hospitality", "negative_drivers": ["Delay"]}).get_json()
    assert j["source"] == "template" and len(j["steps"]) == 4


def test_metrics(client):
    j = client.get("/api/v1/metrics").get_json()
    assert {"evaluation", "policy", "calibration_bins", "decile_lift"} <= set(j)


def test_swagger_spec(client):
    spec = client.get("/apispec_1.json").get_json()
    for path in ("/api/v1/health", "/api/v1/predict", "/api/v1/predict/batch", "/api/v1/generate-journey", "/api/v1/metrics"):
        assert path in spec["paths"]
    assert client.get("/apidocs/").status_code == 200
