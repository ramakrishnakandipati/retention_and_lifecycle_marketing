"""Flask REST API for Dynamic Win-Back & Next-Best-Action (Swagger UI at ``/apidocs``).

Endpoints: ``GET /health``, ``POST /api/v1/decide``, ``/api/v1/feedback``, ``/api/v1/evaluate_ope``, ``/api/v1/generate_copy``.
Every request is audit-logged to ``outputs/logs/api_requests.jsonl`` and ``/decide`` latency is tracked against the SLA.
"""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flasgger import Swagger, swag_from  # noqa: E402
from flask import Flask, g, jsonify, request  # noqa: E402
from flask_cors import CORS  # noqa: E402
from pydantic import BaseModel, Field, ValidationError  # noqa: E402

from src.pipeline.inference_engine import POLICIES, get_engine  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.gpu_utils import gpu_telemetry  # noqa: E402
from src.utils.llm_client import get_llm  # noqa: E402
from src.utils.logging_utils import get_logger, log_event  # noqa: E402

log = get_logger("api")
SLA_MS = float(load_config()["api"]["latency_sla_ms"])
_LAT: deque[float] = deque(maxlen=2000)


# ----------------------------------------------------------------------------- schemas
class Context(BaseModel):
    user_id: str = Field("u-1001", description="Customer identifier")
    days_dormant: float = Field(..., ge=0, le=2000, description="Days since last purchase/booking (e.g. 400)")
    historical_ltv: float = Field(..., ge=0, description="Historical customer lifetime value (e.g. 600)")
    gross_margin_rate: float = Field(..., ge=0, le=1, description="Gross margin fraction (e.g. 0.4)")
    touches_last_7d: int = Field(1, ge=0, le=30)
    unopened_streak: int = Field(1, ge=0, le=60)
    sms_opt_in: bool = True
    local_hour: int = Field(9, ge=0, le=23)
    seasonality_delta_days: float = Field(10, ge=-365, le=365, description="Days to seasonal booking/buying peak")
    preferred_channel: Literal["email", "sms", "push"] = "email"
    push_opt_in: bool = True
    email_opt_in: bool = True
    order_value: float | None = Field(None, ge=0, description="Expected order value; default LTV/4")
    price_elasticity: float = Field(1.0, ge=0, le=5)
    industry: Literal["ecommerce", "hospitality"] = "ecommerce"
    persona: str | None = None


class DecideRequest(Context):
    policy: Literal["linear_ts", "neural_ts", "cql"] = "neural_ts"
    include_copy: bool = False
    include_explanation: bool = False
    explore: bool = True


class FeedbackRequest(BaseModel):
    user_id: str = "u-1001"
    arm_id: int = Field(..., ge=0)
    converted: bool = False
    gross_margin: float = Field(0.0, ge=0)
    opted_out: bool = False
    clicked: bool = False
    context: Context | None = None


class OPERequest(BaseModel):
    policies: list[Literal["heuristic", "linear_ts", "neural_ts", "cql", "random"]] = ["heuristic", "linear_ts", "neural_ts", "cql"]
    n_bootstrap: int = Field(300, ge=50, le=2000)
    max_rows: int = Field(30000, ge=1000, le=60000)


class CopyRequest(Context):
    policy: Literal["linear_ts", "neural_ts", "cql"] = "neural_ts"
    arm_id: int | None = Field(None, ge=0, description="Use this arm instead of running the policy")


def _swagger_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic JSON schema -> flat Swagger-2.0 object schema (Optional/anyOf collapsed)."""
    props: dict[str, Any] = {}
    for k, v in model.model_json_schema().get("properties", {}).items():
        if "anyOf" in v:
            v = next((a for a in v["anyOf"] if a.get("type") != "null" and "$ref" not in a), {"type": "object"})
        if "$ref" in v:
            v = {"type": "object", "description": "see Context"}
        props[k] = {kk: vv for kk, vv in v.items() if kk in ("type", "enum", "default", "description", "minimum", "maximum", "items")}
        if "items" in props[k]:
            props[k]["items"] = {"type": "string"}
    return {"type": "object", "properties": props}


def _spec(tag: str, summary: str, model: type[BaseModel] | None, desc: str) -> dict[str, Any]:
    spec: dict[str, Any] = {"tags": [tag], "summary": summary, "description": desc,
                            "responses": {"200": {"description": "OK"}, "422": {"description": "Validation error"}}}
    if model is not None:
        spec["parameters"] = [{"in": "body", "name": "body", "required": True, "schema": _swagger_schema(model)}]
    return spec


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)
    app.config["JSON_SORT_KEYS"] = False
    Swagger(app, config={"headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json", "rule_filter": lambda r: True,
                                                      "model_filter": lambda t: True}],
                         "static_url_path": "/flasgger_static", "swagger_ui": True, "specs_route": "/apidocs/"},
            template={"info": {"title": "Dynamic Win-Back & NBA Orchestration API", "version": "1.0.0",
                               "description": "GPU-accelerated multi-channel win-back next-best-action with guardrail masking, "
                                              "Thompson sampling / CQL policies, OPE and local Qwen3-VL copy generation."}})

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()

    @app.after_request
    def _audit(resp: Any) -> Any:
        if request.path.startswith(("/flasgger_static", "/apispec", "/apidocs")):
            return resp
        ms = (time.perf_counter() - g.t0) * 1000
        body = request.get_json(silent=True) if request.method == "POST" else None
        payload: dict[str, Any] = {"method": request.method, "path": request.path, "status": resp.status_code,
                                   "latency_ms": round(ms, 2), "request": body}
        if request.path == "/api/v1/decide" and resp.status_code == 200:
            d = resp.get_json()
            payload["response"] = {k: d.get(k) for k in ("arm_id", "policy", "propensity", "expected_net_reward", "n_allowed_arms", "latency_ms")}
            payload["sla_ok"] = d["latency_ms"] < SLA_MS
        log_event("logs", "api_requests.jsonl", payload)
        return resp

    @app.errorhandler(ValidationError)
    def _val(e: ValidationError) -> Any:
        return jsonify({"error": "validation_error", "details": e.errors(include_url=False, include_context=False)}), 422

    @app.errorhandler(KeyError)
    def _key(e: KeyError) -> Any:
        return jsonify({"error": "not_found", "message": str(e).strip("'\"")}), 404

    @app.errorhandler(Exception)
    def _err(e: Exception) -> Any:
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify({"error": e.name, "message": e.description}), e.code
        log.exception("unhandled error")
        return jsonify({"error": "internal_error", "message": f"{type(e).__name__}: {e}"}), 500

    @app.get("/health")
    @swag_from(_spec("system", "Service health", None, "GPU status, CUDA device, VRAM, loaded model versions and local LLM connectivity."))
    def health() -> Any:
        eng = get_engine()
        lat = sorted(_LAT)
        sla = {"tracked": len(lat), "sla_ms": SLA_MS}
        if lat:
            sla.update(p50=lat[len(lat) // 2], p95=lat[int(len(lat) * 0.95) - 1], p99=lat[min(int(len(lat) * 0.99), len(lat) - 1)],
                       within_sla=sum(1 for v in lat if v < SLA_MS) / len(lat))
        return jsonify({"status": "ok", "gpu": gpu_telemetry(), "models": eng.model_versions(), "policies": list(POLICIES),
                        "llm": get_llm().health(), "decision_latency_sla": sla})

    @app.post("/api/v1/decide")
    @swag_from(_spec("decision", "Real-time Next-Best-Action", DecideRequest,
                     "Applies the Action Masking Layer, runs GPU policy inference and returns the selected arm, masked arms with "
                     "rejection reasons, clipped propensity, expected net reward, latency and optional LLM copy."))
    def decide() -> Any:
        req = DecideRequest.model_validate(request.get_json(force=True, silent=False))
        d = req.model_dump()
        out = get_engine().decide(d, req.policy, req.include_copy, req.include_explanation, req.explore)
        _LAT.append(out["latency_ms"])
        out["sla_ok"] = out["latency_ms"] < SLA_MS
        return jsonify(out)

    @app.post("/api/v1/feedback")
    @swag_from(_spec("learning", "Delayed-reward online bandit update", FeedbackRequest,
                     "Ingests a delayed reward event, updates the Linear-TS posterior (B, b, Cholesky) and Neural-TS last layer on GPU, "
                     "and checkpoints weights to outputs/models/."))
    def feedback() -> Any:
        req = FeedbackRequest.model_validate(request.get_json(force=True))
        ctx = req.context.model_dump() if req.context else None
        return jsonify(get_engine().feedback(req.user_id, req.arm_id, req.converted, req.gross_margin, req.opted_out, req.clicked, ctx))

    @app.post("/api/v1/evaluate_ope")
    @swag_from(_spec("evaluation", "Off-policy evaluation (SNIPS, DM, DR)", OPERequest,
                     "Compares candidate policies against the historical logging policy; results are saved to outputs/metrics/."))
    def evaluate_ope() -> Any:
        req = OPERequest.model_validate(request.get_json(silent=True) or {})
        res = get_engine().evaluate_ope(list(req.policies), req.n_bootstrap, req.max_rows)
        return jsonify(res)

    @app.post("/api/v1/generate_copy")
    @swag_from(_spec("llm", "Local Qwen3-VL copy + rationale", CopyRequest,
                     "Generates tailored win-back copy and an executive decision rationale with the local qwen3-vl-30b-a3b-instruct "
                     "model (template fallback if offline). Prompts/responses are logged to outputs/logs/llm_generation.jsonl."))
    def generate_copy() -> Any:
        req = CopyRequest.model_validate(request.get_json(force=True))
        eng, llm = get_engine(), get_llm()
        d = req.model_dump()
        dec = eng.decide(d, req.policy, explore=False)
        if req.arm_id is not None:
            dec["selected_arm"] = eng.reg.describe(req.arm_id); dec["arm_id"] = req.arm_id
        arm = dec["selected_arm"]
        creative = llm.generate_copy(arm, d, req.persona)
        rationale = llm.explain_decision({**dec, "arm": arm, "expected_reward": dec["expected_net_reward"], "context": d})
        return jsonify({"arm": arm, "creative": creative, "rationale": rationale, "masked_summary": dec["masked_summary"]})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "5057")), debug=False, threaded=True)
