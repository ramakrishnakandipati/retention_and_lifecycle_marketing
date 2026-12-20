"""Flask REST API for proactive churn prevention (Swagger UI at /apidocs).

Run:  python -m api.app      (port 5000)
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal

from flasgger import Swagger
from flask import Flask, g, jsonify, request
from pydantic import BaseModel, Field, ValidationError, model_validator

from src.pipeline.inference import ModelsNotTrained, SurvivalService
from src.utils.config import load_config, output_dir


class Customer(BaseModel):
    customer_id: str | int | None = None
    vertical: Literal["hotel_loyalty", "subscription_retail"] = "hotel_loyalty"
    ipt_ratio: float = Field(1.0, ge=0, le=50)
    ipt_acceleration: float = Field(0.0, ge=-365, le=365)
    email_open_velocity_ratio: float = Field(1.0, ge=0, le=20)
    app_session_slope_14d: float = Field(0.0, ge=-20, le=20)
    points_redemption_dormancy_days: float = Field(30.0, ge=0, le=2000)
    points_to_reward_ratio: float = Field(0.5, ge=0, le=20)
    post_stay_support_sentiment: float | None = Field(None, ge=-1, le=1)
    ticket_text: str | None = Field(None, max_length=4000)
    unresolved_ticket_flag: int = Field(0, ge=0, le=1)
    loyalty_tier: int = Field(0, ge=0, le=3)
    tenure_months: float | None = Field(None, ge=0, le=600)
    season_month: int = Field(6, ge=1, le=12)
    predicted_ltv_net_margin: float = Field(300.0, ge=0)


class PredictRequest(BaseModel):
    customer: Customer | None = None
    customers: list[Customer] | None = Field(None, max_length=5000)

    @model_validator(mode="after")
    def _one(self):
        if (self.customer is None) == (self.customers is None):
            raise ValueError("provide exactly one of 'customer' or 'customers'")
        return self

    def records(self) -> list[dict[str, Any]]:
        cs = [self.customer] if self.customer else self.customers
        return [{k: v for k, v in c.model_dump().items() if v is not None} for c in cs]


class RecommendRequest(PredictRequest):
    tau_seg: float | None = Field(None, gt=0, lt=1)
    generate_copy: bool = True


class SimulateRequest(BaseModel):
    tau_seg: float | None = Field(None, gt=0, lt=1)
    budget: float | None = Field(None, ge=0)
    churn_prob_threshold: float | None = Field(None, gt=0, lt=1)


def create_app(service: SurvivalService | None = None) -> Flask:
    app = Flask(__name__)
    app.config["SWAGGER"] = {"title": "Proactive Churn Prevention API", "uiversion": 3, "openapi": "3.0.2"}
    Swagger(app, template={"info": {"title": "Proactive Churn Prevention API", "version": "1.0.0",
                                    "description": "Survival (time-to-event) churn prediction, guardrailed retention decisions, policy simulation."}})
    svc = service or SurvivalService()
    app.extensions["svc"] = svc
    audit = logging.getLogger("api.audit")
    if not audit.handlers:
        h = logging.FileHandler(output_dir("logs") / "api_audit.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(message)s"))
        audit.addHandler(h)
        audit.setLevel(logging.INFO)
        audit.propagate = False

    @app.before_request
    def _t0():
        g.t0 = time.perf_counter()

    @app.after_request
    def _audit(resp):
        audit.info(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": request.method, "path": request.path,
                               "status": resp.status_code, "ms": round((time.perf_counter() - g.t0) * 1000, 1)}))
        return resp

    @app.errorhandler(ValidationError)
    def _val(e: ValidationError):
        return jsonify({"error": "validation_error", "details": json.loads(e.json())}), 422

    @app.errorhandler(ModelsNotTrained)
    def _nt(e):
        return jsonify({"error": "models_not_trained", "message": str(e)}), 503

    @app.errorhandler(404)
    def _404(e):
        return jsonify({"error": "not_found"}), 404

    def body() -> dict:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValidationError.from_exception_data("request", [{"type": "dict_type", "loc": ("body",), "input": data}])
        return data

    @app.get("/health")
    def health():
        """Service health, model versions, GPU and local-LLM status.
        ---
        tags: [System]
        responses:
          200: {description: Health snapshot}
        """
        return jsonify(svc.health())

    @app.post("/api/v1/predict/survival")
    def predict():
        """Survival curve S(t|x), hazard h(t|x), median remaining lifetime and risk percentile.
        ---
        tags: [Prediction]
        requestBody:
          required: true
          content:
            application/json:
              schema:
                type: object
                properties:
                  customer: {type: object, example: {ipt_ratio: 2.1, email_open_velocity_ratio: 0.4, points_redemption_dormancy_days: 90}}
                  customers: {type: array, items: {type: object}}
        responses:
          200: {description: "Survival predictions at t = 7, 14, 30, 60, 90, 180 days"}
          422: {description: Validation error}
          503: {description: Models not trained}
        """
        req = PredictRequest(**body())
        res = svc.predict(req.records())
        return jsonify({"model": svc.model_versions().get("best"), "count": len(res), "predictions": res})

    @app.post("/api/v1/decision/recommend")
    def recommend():
        """Quadrant, offer, expected tenure lift, net margin delta and AI outreach copy.
        ---
        tags: [Decision]
        requestBody:
          required: true
          content:
            application/json:
              schema:
                type: object
                properties:
                  customer: {type: object, example: {ipt_ratio: 2.4, ipt_acceleration: 10, email_open_velocity_ratio: 0.3, ticket_text: "Still unresolved, very frustrated", unresolved_ticket_flag: 1, predicted_ltv_net_margin: 600}}
                  customers: {type: array, items: {type: object}}
                  tau_seg: {type: number, example: 0.65}
                  generate_copy: {type: boolean, example: true}
        responses:
          200: {description: Recommendation(s)}
          422: {description: Validation error}
        """
        req = RecommendRequest(**body())
        res = svc.recommend(req.records(), with_copy=req.generate_copy, tau_seg=req.tau_seg)
        return jsonify({"count": len(res), "recommendations": res})

    @app.post("/api/v1/simulate/policy")
    def simulate():
        """Portfolio ROI of the survival margin-guarded policy vs. the naive 30-day churn baseline.
        ---
        tags: [Simulation]
        requestBody:
          content:
            application/json:
              schema:
                type: object
                properties:
                  tau_seg: {type: number, example: 0.65}
                  budget: {type: number, example: 20000}
                  churn_prob_threshold: {type: number, example: 0.35}
        responses:
          200: {description: Simulation result}
        """
        req = SimulateRequest(**(request.get_json(silent=True) or {}))
        return jsonify(svc.simulate(req.tau_seg, req.budget, req.churn_prob_threshold))

    @app.get("/api/v1/metrics")
    def metrics():
        """Saved model comparison metrics (C-index, IBS, AUC(t)) and guardrail simulation.
        ---
        tags: [System]
        responses:
          200: {description: Metrics JSON}
          503: {description: Not trained}
        """
        return jsonify(svc.metrics())

    return app


if __name__ == "__main__":
    c = load_config()["api"]
    create_app().run(host=c["host"], port=c["port"], debug=False, threaded=True)
