# API Reference

Base URL `http://127.0.0.1:5000` - interactive docs at `/apidocs`. Errors: `422` (validation, JSON `details`), `503` (models not trained).

Customer fields (all optional, defaults shown): `vertical` (`hotel_loyalty`|`subscription_retail`), `ipt_ratio=1.0`, `ipt_acceleration=0`, `email_open_velocity_ratio=1.0`, `app_session_slope_14d=0`, `points_redemption_dormancy_days=30`, `points_to_reward_ratio=0.5`, `post_stay_support_sentiment` (-1..1; else scored from `ticket_text`), `ticket_text`, `unresolved_ticket_flag=0|1`, `loyalty_tier=0..3`, `tenure_months`, `season_month=1..12`, `predicted_ltv_net_margin=300`.

## GET /health
```bash
curl http://127.0.0.1:5000/health
```
Returns `status`, `model_versions`, `gpu` (device name, VRAM, fallback flag), `llm` (`available`, `fallback_active`).

## POST /api/v1/predict/survival
```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict/survival -H "Content-Type: application/json" \
  -d '{"customer": {"ipt_ratio": 2.4, "email_open_velocity_ratio": 0.3, "points_redemption_dormancy_days": 150}}'
```
Body: `customer` **or** `customers` (batch <= 5000). Response per customer: `survival` {7,14,30,60,90,180}, `hazard` (same keys), `median_remaining_lifetime_days` (null if S stays >= 0.5 through day 365), `risk_percentile` (vs. test-set risk distribution).

## POST /api/v1/decision/recommend
```bash
curl -X POST http://127.0.0.1:5000/api/v1/decision/recommend -H "Content-Type: application/json" \
  -d '{"customer": {"ipt_ratio": 2.2, "ipt_acceleration": 10, "unresolved_ticket_flag": 1, "ticket_text": "Still unresolved, very frustrated", "predicted_ltv_net_margin": 600}, "tau_seg": 0.65}'
```
Response: `quadrant`, `survival_at_decision_day`, `hazard_slope`, `recommended_offer`, `incentive_cost`, `expected_tenure_lift_days` ($\Delta\mathbb E[T]$), `net_margin_delta`, `next_action`, `top_drivers`, `outreach_copy`, `copy_source` (`llm`|`fallback`). Set `"generate_copy": false` to skip copy.

## POST /api/v1/simulate/policy
```bash
curl -X POST http://127.0.0.1:5000/api/v1/simulate/policy -H "Content-Type: application/json" -d '{"tau_seg": 0.6, "budget": 20000}'
```
Response: `quadrant_counts`, `survival_policy`, `naive_policy` (`n_treated`, `spend`, `net_margin`, `tenure_lift_pct_*`), `promo_spend_saved_pct`. Evaluated on the held-out synthetic test set against ground-truth counterfactuals.

## GET /api/v1/metrics
```bash
curl http://127.0.0.1:5000/api/v1/metrics
```
Model comparison (Uno/Harrell C, AUC(t), IBS, latency), ensemble spec and guardrail simulation.
