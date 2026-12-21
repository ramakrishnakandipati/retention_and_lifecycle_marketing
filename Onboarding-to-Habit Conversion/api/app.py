"""Flask REST API (Swagger UI at /apidocs).

Scoring: $\\hat p_i=\\sigma(a f(\\mathbf x_i)+b)$ over $[\\mathbf x^{tab}\\parallel\\mathbf x^{friction}\\parallel\\mathbf z^{seq}]$,
drivers from TreeSHAP $f=\\phi_0+\\sum_j\\phi_j$, cohort from the Propensity x Friction router.
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from flasgger import Swagger  # noqa: E402
from flask import Flask, g, jsonify, request  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.data.schema import BatchRequest, JourneyRequest, PredictRequest  # noqa: E402
from src.utils.config import METRICS, MODELS  # noqa: E402
from src.utils.gpu_manager import gpu_info  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("api", "api_inference.log")


def create_app(predictor=None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    Swagger(app, template={"info": {"title": "Onboarding-to-Habit Activation API", "version": "1.0.0",
                                    "description": "60-day second-order activation scoring, SHAP drivers, guardrail policy, local Qwen3-VL journeys."}})
    state = {"pred": predictor}

    def pred():
        if state["pred"] is None:
            from src.inference import Predictor
            state["pred"] = Predictor()
        return state["pred"]

    @app.before_request
    def _t():
        g.t = time.perf_counter()
        g.rid = uuid.uuid4().hex[:8]

    @app.after_request
    def _a(resp):
        ms = (time.perf_counter() - g.t) * 1000
        resp.headers["X-Latency-ms"] = f"{ms:.1f}"
        resp.headers["X-Request-Id"] = g.rid
        if request.path.startswith("/api/"):
            log.info(f"{request.method} {request.path} {resp.status_code} {ms:.1f}ms rid={g.rid}")
        return resp

    def err(code, msg, details=None):
        return jsonify({"error": {"code": code, "message": msg, "details": details}, "request_id": g.rid}), code

    @app.errorhandler(ValidationError)
    def _ve(e):
        return err(422, "validation_error", json.loads(e.json()))

    @app.errorhandler(ValueError)
    def _val(e):
        return err(400, str(e))

    @app.errorhandler(404)
    def _nf(e):
        return err(404, "not_found")

    @app.errorhandler(Exception)
    def _x(e):
        log.exception("unhandled")
        return err(500, "internal_error", type(e).__name__)

    def body():
        j = request.get_json(silent=True)
        if j is None:
            raise ValueError("JSON body required")
        return j

    @app.get("/api/v1/health")
    def health():
        """Service health
        ---
        tags: [system]
        responses:
          200: {description: GPU status, model versions, local Qwen3-VL connectivity}
        """
        man = None
        mp = MODELS / "manifest.json"
        if mp.exists():
            man = json.loads(mp.read_text())
        llm = pred().llm.health() if (mp.exists() or state["pred"]) else None
        return jsonify({"status": "ok" if man else "no_artifacts", "gpu": gpu_info(), "models": man, "llm": llm})

    @app.post("/api/v1/predict")
    def predict():
        """Score a single customer
        ---
        tags: [scoring]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [domain]
              properties:
                domain: {type: string, enum: [ecommerce, hospitality]}
                order_value: {type: number, example: 60}
                n_items: {type: integer, example: 2}
                category_breadth: {type: integer, example: 2}
                discount_frac: {type: number, example: 0.1}
                margin_pct: {type: number, example: 0.3}
                promised_hours: {type: number, example: 72}
                actual_hours: {type: number, example: 110}
                issue_reported: {type: integer, example: 1}
                app_install_hour: {type: number, example: 5}
                events:
                  type: array
                  items: {type: object, properties: {action: {type: string, example: track_delivery}, hours_since_t0: {type: number, example: 3}}}
                with_message: {type: boolean, example: false}
        responses:
          200: {description: propensity, Markov LL, SHAP drivers, guardrail cohort/action, optional Qwen message}
          422: {description: validation error}
        """
        req = PredictRequest(**body())
        res = pred().score([req])[0]
        res["actions_observed_cutoff_hours"] = pred().obs_h
        if req.with_message:
            res["message"] = pred().message_for(req, res)
        return jsonify(res)

    @app.post("/api/v1/predict/batch")
    def predict_batch():
        """High-throughput batch scoring
        ---
        tags: [scoring]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                customers: {type: array, items: {type: object}}
        responses:
          200: {description: per-customer results + cohort summary}
        """
        req = BatchRequest(**body())
        t = time.perf_counter()
        rows = pred().score(req.customers, explain=False)
        df = pd.DataFrame(rows)
        summ = {
            "n": len(df), "mean_propensity": float(df["propensity_60d"].mean()),
            "action_counts": df["action"].value_counts().to_dict(),
            "cohort_counts": df["guardrail_cohort"].value_counts().to_dict(),
            "total_expected_net_cm": float(df["expected_net_cm"].sum()),
            "propensity_deciles": [float(x) for x in df["propensity_60d"].quantile([.1, .25, .5, .75, .9])],
            "scoring_ms": round((time.perf_counter() - t) * 1000, 1),
        }
        return jsonify({"summary": summ, "results": rows})

    @app.post("/api/v1/generate-journey")
    def generate_journey():
        """Generate a multi-step onboarding journey with local Qwen3-VL
        ---
        tags: [llm]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [domain]
              properties:
                domain: {type: string, enum: [ecommerce, hospitality]}
                positive_drivers: {type: array, items: {type: string}}
                negative_drivers: {type: array, items: {type: string}}
        responses:
          200: {description: "journey text + source ('llm' or 'template' fallback)"}
        """
        req = JourneyRequest(**body())
        out = pred().llm.journey(req.domain, req.positive_drivers, req.negative_drivers)
        return jsonify({"domain": req.domain, **out})

    @app.get("/api/v1/metrics")
    def metrics():
        """Saved offline evaluation, calibration bins and policy ROI
        ---
        tags: [system]
        responses:
          200: {description: contents of outputs/metrics}
          404: {description: run run_end_to_end.py first}
        """
        rp = METRICS / "evaluation_report.json"
        if not rp.exists():
            return err(404, "metrics not found; run run_end_to_end.py")
        out = {"evaluation": json.loads(rp.read_text())}
        for key, f in (("policy", "policy_report.json"), ("leakage_audit", "leakage_audit.json")):
            if (METRICS / f).exists():
                out[key] = json.loads((METRICS / f).read_text())
        for key, f in (("calibration_bins", "calibration_bins.csv"), ("decile_lift", "decile_lift.csv"),
                       ("policy_roi_grid", "policy_roi_grid.csv")):
            if (METRICS / f).exists():
                out[key] = pd.read_csv(METRICS / f).to_dict("records")
        return jsonify(out)

    return app


if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    create_app().run(host="0.0.0.0", port=port, debug=False)
