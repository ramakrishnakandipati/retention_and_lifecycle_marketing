"""Production Flask REST API (Swagger UI at /apidocs).

Run:  python -m src.api.app      (host/port from API_HOST / API_PORT)
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from flasgger import Swagger
from flask import Flask, jsonify, request

from src.policy import guardrails as gr
from src.policy.llm_copywriter import audit_banner, generate_copy, llm_status
from src.policy.service import FEATURE_BOUNDS, ValidationError, get_service, validate_features
from src.utils.config import load_config
from src.utils.gpu_utils import cuda_info, gpu_name
from src.utils.logger import get_logger
from src.utils.math_formulas import methodology_payload

log = get_logger("api")

SWAGGER_TEMPLATE = {
    "info": {"title": "Margin-Aware Retention Offers API", "version": "1.0.0",
             "description": "CATE-based retention offer scoring with margin, LCB and ghost-holdout guardrails."},
    "definitions": {
        "CustomerFeatures": {"type": "object", "required": list(FEATURE_BOUNDS),
                             "properties": {**{k: {"type": "number", "minimum": v[0], "maximum": v[1], "default": v[2]} for k, v in FEATURE_BOUNDS.items()},
                                            "customer_id": {"type": "string"}, "favorite_category": {"type": "string"},
                                            "loyalty_tier": {"type": "string"}}},
    },
}


def _guard_from(body: dict, cfg: dict) -> gr.GuardrailConfig:
    return gr.GuardrailConfig.from_config(cfg, lcb_alpha=body.get("lcb_alpha"), margin_floor=body.get("margin_floor"),
                                          ghost_holdout_pct=body.get("ghost_holdout_pct"))


def _num(body: dict, key: str, default: float, lo: float, hi: float) -> float:
    v = body.get(key, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValidationError(f"'{key}' must be numeric")
    if not (lo <= v <= hi):
        raise ValidationError(f"'{key}'={v} outside [{lo}, {hi}]")
    return v


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    Swagger(app, template=SWAGGER_TEMPLATE)
    cfg = load_config()

    @app.errorhandler(ValidationError)
    def _bad(e):
        return jsonify(error="validation_error", message=str(e)), 400

    @app.errorhandler(404)
    def _nf(e):
        return jsonify(error="not_found", message="unknown route"), 404

    @app.errorhandler(Exception)
    def _err(e):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify(error=e.name.lower().replace(" ", "_"), message=e.description), e.code
        log.exception("unhandled")
        return jsonify(error="internal_error", message=str(e)), 500

    def body_json() -> dict:
        b = request.get_json(silent=True)
        if not isinstance(b, dict):
            raise ValidationError("request body must be a JSON object")
        return b

    @app.get("/health")
    def health():
        """Service health: GPU, loaded model metadata and local Qwen3-VL connectivity.
        ---
        tags: [System]
        responses:
          200: {description: Health report}
        """
        svc = get_service()
        return jsonify(status="ok", gpu={"name": gpu_name(), **cuda_info()},
                       model={"best_model": svc.best, "selected_on": svc.registry["selected_on"],
                              "features": svc.registry["features"], "default_discount": svc.registry["discount"]},
                       llm=llm_status(), time=time.strftime("%Y-%m-%dT%H:%M:%S"))

    @app.get("/api/v1/methodology")
    def methodology():
        """Equations (LaTeX), causal assumptions, quadrant rules and active guardrail thresholds.
        ---
        tags: [Methodology]
        responses:
          200: {description: Methodology}
        """
        g = gr.GuardrailConfig.from_config(cfg)
        return jsonify({**methodology_payload(), "active_guardrails": g.as_dict(),
                        "economics": cfg["economics"], "propensity_clip": cfg["policy"]["propensity_clip"]})

    @app.post("/api/v1/score/single")
    def score_single():
        """Score one customer.
        ---
        tags: [Scoring]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [customer]
              properties:
                customer: {$ref: '#/definitions/CustomerFeatures'}
                discount: {type: number, default: 0.2, description: "discount depth (0.01-0.5)"}
                offer_type: {type: string, enum: [discount, points], default: discount}
                points_value: {type: number, default: 500}
                lcb_alpha: {type: number, default: 0.05}
                margin_floor: {type: number, default: 0.15}
                ghost_holdout_pct: {type: number, default: 0.05}
                generate_copy: {type: boolean, default: false}
        responses:
          200: {description: Decision with CATE, CI, quadrant, guardrail trace}
          400: {description: Validation error}
        """
        b = body_json()
        if "customer" not in b:
            raise ValidationError("missing 'customer'")
        cust = validate_features(b["customer"])
        disc = _num(b, "discount", cfg["economics"]["default_discount"], 0.01, 0.5)
        g = _guard_from(b, cfg)
        svc = get_service()
        dec = svc.score_frame(pd.DataFrame([cust]), disc, g, audit=True).iloc[0]
        out = {
            "customer_id": cust["customer_id"], "model": svc.best, "discount": disc,
            "tau_margin": float(dec.tau_margin), "tau_margin_ci95": [float(dec.tau_margin_lo95), float(dec.tau_margin_hi95)],
            "tau_margin_lcb": float(dec.tau_margin_lcb), "tau_renewal": float(dec.tau_r),
            "baseline_renewal_prob": float(dec.p0), "expected_net_lift": float(dec.expected_net_lift),
            "quadrant": dec.quadrant,
            "guardrails": {"positive_cate": bool(dec.flag_positive_cate), "lcb_above_threshold": bool(dec.flag_lcb_ok),
                           "margin_floor_ok": bool(dec.flag_margin_floor_ok), "post_discount_margin_pct": float(dec.post_discount_margin_pct),
                           "is_ghost_holdout": bool(dec.is_ghost_holdout)},
            "reasons": dec.reasons.split("|"), "action": dec.action,
        }
        if b.get("generate_copy") and dec.action == "SEND_OFFER" and dec.quadrant == "Persuadable":
            ot = b.get("offer_type", "discount")
            out["copy"] = generate_copy(cust, ot, float(b.get("points_value", 500)) if ot == "points" else disc)
        elif b.get("generate_copy"):
            out["copy"] = {"copy": None, "note": "copy is generated only for approved Persuadables"}
        return jsonify(out)

    @app.post("/api/v1/score/batch")
    def score_batch():
        """Vectorised scoring for many customers with portfolio KPIs.
        ---
        tags: [Scoring]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [customers]
              properties:
                customers: {type: array, items: {$ref: '#/definitions/CustomerFeatures'}}
                discount: {type: number, default: 0.2}
                lcb_alpha: {type: number}
                margin_floor: {type: number}
                ghost_holdout_pct: {type: number}
        responses:
          200: {description: Per-customer decisions and summary KPIs}
        """
        b = body_json()
        rows = b.get("customers")
        if not isinstance(rows, list) or not rows:
            raise ValidationError("'customers' must be a non-empty array")
        if len(rows) > 50000:
            raise ValidationError("batch limited to 50,000 customers")
        feats = pd.DataFrame([validate_features({**c, "customer_id": c.get("customer_id", f"B{i}")}) for i, c in enumerate(rows)])
        disc = _num(b, "discount", cfg["economics"]["default_discount"], 0.01, 0.5)
        g = _guard_from(b, cfg)
        dec = get_service().score_frame(feats, disc, g, audit=True)
        sent = dec[dec.action == "SEND_OFFER"]
        reasons = dec[dec.action == "SUPPRESS"].reasons.str.split("|").explode().value_counts().to_dict()
        summary = {
            "n_customers": len(dec), "offers_sent": int(len(sent)), "suppressed": int(len(dec) - len(sent)),
            "total_incremental_net_margin": float(sent.tau_margin.sum()),
            "cannibalization_saved": float(dec[(dec.action == "SUPPRESS")].cannibalized_margin.sum()),
            "expected_incentive_spend": float(sent.expected_incentive_spend.sum()),
            "roi": float(sent.tau_margin.sum() / sent.expected_incentive_spend.sum()) if len(sent) else None,
            "quadrant_counts": dec.quadrant.value_counts().to_dict(), "suppression_breakdown": reasons,
            "ghost_holdout_count": int(dec.is_ghost_holdout.sum()),
        }
        keep = ["customer_id", "quadrant", "tau_margin", "tau_margin_lcb", "tau_r", "p0", "action", "reasons"]
        return jsonify(summary=summary, decisions=dec[keep].round(5).to_dict("records"))

    @app.post("/api/v1/policy/simulate")
    def simulate():
        """Simulate portfolio outcome for a discount depth, LCB level and margin floor.
        ---
        tags: [Policy]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                discount: {type: number, default: 0.2}
                lcb_alpha: {type: number, default: 0.05}
                margin_floor: {type: number, default: 0.15}
                ghost_holdout_pct: {type: number, default: 0.05}
        responses:
          200: {description: Policy comparison (blanket, churn-only, naive uplift, margin-aware)}
        """
        b = body_json() if request.data else {}
        g0 = cfg["guardrails"]
        res = get_service().simulate(_num(b, "discount", cfg["economics"]["default_discount"], 0.01, 0.5),
                                     _num(b, "lcb_alpha", g0["lcb_alpha"], 0.001, 0.5),
                                     _num(b, "margin_floor", g0["margin_floor"], 0.0, 0.9),
                                     _num(b, "ghost_holdout_pct", g0["ghost_holdout_pct"], 0.0, 0.5))
        return jsonify(res)

    @app.post("/api/v1/llm/audit-banner")
    def banner():
        """Audit a promo banner image (base64) against the approved offer using Qwen3-VL.
        ---
        tags: [LLM]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [image_base64]
              properties:
                image_base64: {type: string}
                mime: {type: string, default: image/png}
                offer_type: {type: string, default: discount}
                value: {type: number, default: 0.2}
        responses:
          200: {description: Audit result (passed=null when LLM offline)}
        """
        import base64
        b = body_json()
        try:
            img = base64.b64decode(b["image_base64"], validate=True)
        except Exception:
            raise ValidationError("'image_base64' must be valid base64")
        return jsonify(audit_banner(img, b.get("offer_type", "discount"), float(b.get("value", 0.2)), b.get("mime", "image/png")))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "5055")), debug=False, threaded=True)
