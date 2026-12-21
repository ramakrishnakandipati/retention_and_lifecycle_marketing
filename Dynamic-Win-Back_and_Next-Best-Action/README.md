# Dynamic Win-Back & Next-Best-Action (NBA) Orchestration

GPU-accelerated multi-channel win-back for **dormant customers (9+ months inactive)**. For every decision the system chooses one arm of
**Channel × Offer Tier × Creative Theme × Send Window** (3 × 5 × 4 × 3 = 180 arms) **or the persistent No-Touch Holdout**, maximising a
margin- and fatigue-adjusted net reward while a deterministic guardrail layer enforces frequency caps, quiet hours, channel opt-ins, a fatigue
limit and a contribution-margin floor. A local `qwen3-vl-30b-a3b-instruct` model writes the creative and explains each decision.

| Layer | What it is |
|---|---|
| Policies (all PyTorch CUDA, CPU fallback) | Linear Thompson Sampling / LinUCB (batched `torch.linalg` Cholesky), Neural-TS (residual net + exact Bayesian last layer, bf16 AMP), Conservative Q-Learning for 14-day sequences |
| Nuisance models | GPU XGBoost (`device="cuda"`, `tree_method="hist"`): reward $\hat\mu(x,a)$, logging propensity $\hat\pi_0(a\mid x)$, conversion and opt-out classifiers |
| Evaluation | IPS / SNIPS / DM / Doubly-Robust OPE with user-clustered bootstrap CIs, closed-loop 14-day simulator rollouts, online regret, guardrail audit |
| Serving | Flask + flasgger (`/apidocs`), Pydantic validation, JSON audit log, **< 25 ms** decision SLA tracking |
| UI | 6-tab Streamlit workbench (tab 6 = end-to-end flow with worked examples and per-stage metrics) |
| Artifacts | Everything lands in a centrally managed, indexed `outputs/` tree (`src/utils/output_manager.py`) |

> **Everything below was measured by `python scripts/run_e2e.py` on one RTX 3090 against a *synthetic* simulator with a hidden ground truth.**
> The numbers show that the machinery works and how the policies compare in that world; they are not a forecast for a real customer base.

---

## Quick start

```bash
pip install -r requirements.txt
playwright install chromium            # only for screenshots / the browser test
cp .env.example .env                   # optional: OPENAI_BASE_URL, LLM_MODEL, ports

python scripts/run_e2e.py              # ~3.5 min on an RTX 3090: data -> train -> OPE -> plots -> latency -> LLM demo
python api/app.py                      # http://127.0.0.1:5057/apidocs
streamlit run ui/streamlit_app.py      # http://localhost:8501
python scripts/capture_screenshots.py  # 7 screenshots into outputs/screenshots/
python scripts/build_readme_flow.py    # regenerate the README flow section from outputs/metrics/end_to_end_flow.json
pytest -q                              # 45 tests (unit, API, outputs validity, headless-browser)
```

The local LLM is optional: with the server offline every LLM feature falls back to a deterministic template (logged with `fallback: true`).
Note that a 30B model loaded in LM Studio occupies most of a 24 GB card; `run_e2e.py` therefore runs the GPU-heavy training *before* the first LLM call.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    S[Synthetic simulator<br/>50k dormant users x 14 days] --> L[(Logged data<br/>stochastic logging policy + propensities)]
  end
  L --> M1[Linear-TS GPU] & M2[Neural-TS GPU] & M3[CQL GPU] & M4[GPU XGBoost<br/>mu_hat, pi0_hat]
  subgraph Decision service
    C[Customer context] --> F[Feature engineering] --> K[Action Masking Layer A_t]
    K --> P[Policy sample / argmax over A_t] --> E[eps-floor + propensity clip] --> O[Arm + masked reasons + latency]
    O --> Q[Qwen3-VL copy + diagnostics]
  end
  M1 & M2 & M3 --> P
  O -. delayed reward .-> FB[/api/v1/feedback<br/>rank-1 posterior update/] -. checkpoint .-> M1
  M4 & L --> OPE[SNIPS / DM / DR + bootstrap CI]
  M1 & M2 & M3 --> OPE
```

### Per-request flow (`src/pipeline/inference_engine.py`)

1. Request → context tensor (defaults documented in `InferenceEngine.to_ctx`).
2. **Mask**: boolean `[|A|]` allowed set + bitmask of violated rules per arm (opt-in, frequency cap, quiet hours / elapsed window, margin floor, fatigue streak). Holdout is always allowed.
3. **Sample**: one posterior draw $\tilde\theta$ (Linear/Neural-TS) or $\arg\max Q$ (CQL), argmax over allowed arms; with probability $\epsilon$ explore uniformly inside $\mathcal{A}_t$.
4. **Propensity**: $p=(1-\epsilon)\,\mathbb{P}_\pi(\text{chosen})+\epsilon/|\mathcal{A}_t|$ (32 Monte-Carlo draws), clipped below at 0.01.
5. Optional Qwen3-VL creative + executive explanation (off the latency-critical path, `include_copy` / `include_explanation`).

## Repository layout

```
configs/config.yaml          action space, guardrails, reward, GPU model + LLM hyper-parameters
src/utils/                   output_manager (outputs/ tree + manifest), gpu_utils, logging_utils, llm_client, config
src/data/                    action_space (z_a, 181-arm registry), synthetic_generator (simulator), feature_engineering (phi)
src/guardrails/              action_masking (vectorised A_t + reasons)
src/models/                  linear_thompson_gpu, neural_thompson_gpu, offline_cql_gpu, reward_propensity_gpu
src/evaluation/              ope_estimators, plots, feature_visualizer
src/pipeline/                train_pipeline (train + evaluate), inference_engine, policies
api/app.py                   Flask + Swagger         ui/streamlit_app.py   6-tab workbench (+ flow_tab.py)
scripts/run_e2e.py, capture_screenshots.py           tests/  guardrails+math, api+artifacts, playwright
```

## `outputs/` guide

Created and indexed by `OutputManager` (`outputs/manifest.json`); the content is git-ignored, folders are kept with `.gitkeep`.

| Folder | Contents |
|---|---|
| `models/` | `linear_thompson_gpu.pt` ($L_t$, $B_t$, $\hat\theta_t$), `neural_thompson_gpu.pt`, `offline_cql_gpu.pt`, `xgb_reward_nuisance.json`, `xgb_propensity_model.json`, `feature_preprocessor.joblib` (+ auxiliary `xgb_conversion_model.json`, `xgb_optout_model.json`) |
| `plots/` (300 DPI) | cumulative regret, Neural-TS loss, CQL Bellman / conservative loss, OPE comparison with CIs, uplift-vs-opt-out Pareto, calibration |
| `feature_visualizations/` | dormancy & seasonality, fatigue decay, arm-allocation heatmap, guardrail funnel, TreeSHAP importance |
| `screenshots/` | Swagger UI with a live call + the 6 Streamlit tabs, including `streamlit_tab6_end_to_end_flow.png` (Playwright, 1920 px wide) |
| `metrics/` | `training_history.jsonl`, `ope_evaluation_summary.json`, `policy_kpi_comparison.csv`, `guardrail_audit_stats.json`, `inference_latency_bench.json`, `training_summary.json` (per-stage training metrics), `end_to_end_flow.json` (every stage's metrics and worked examples), `sample_inference_demo.json` |
| `logs/` | `pipeline_execution.log`, `api_requests.jsonl`, `llm_generation.jsonl` |

## End-to-end flow with worked examples and per-stage metrics

<!-- FLOW:START -->
### Overall metrics

Measured on NVIDIA GeForce RTX 3090 with 50,000 simulated dormant customers; generated 2026-12-21 00:38:59.

| Best net reward / user | Best conversion | Opt-out vs Batch-and-Blast | Oracle headroom captured | Guardrail violations | GPU decision P99 |
|---|---|---|---|---|---|
| Linear-TS 4.60 | Neural-TS 24.6% | -81% … -65% | 59% (best) | 0.00% | 7.9 ms |

**Scorecard against the brief's targets**

| target / goal | spec | measured | status |
|---|---|---|---|
| Opt-out reduction vs Batch-and-Blast | ≈ −30% | Linear-TS -73%, Neural-TS -65%, Offline CQL -81% | met |
| Conversion lift vs Batch-and-Blast | +10–20% | Linear-TS -7.2%, Neural-TS +9.5%, Offline CQL -0.4% | not met (best Neural-TS +9.5%) |
| Net reward per user vs Batch-and-Blast | higher | Linear-TS 4.60, Neural-TS 3.60, Offline CQL 2.93 vs -6.65 | met |
| Net reward vs rule-based heuristic | higher | Linear-TS +2.06, Neural-TS +1.06, Offline CQL +0.39 | met |
| Guardrail violations, learned policies | 0% | Linear-TS 0.0%, Neural-TS 0.0%, Offline CQL 0.0% | met |
| Decision latency P99 (GPU) | < 25 ms | Linear-TS 3.2 ms, Neural-TS 7.9 ms, CQL 3.0 ms | met |
| OPE accuracy (DR vs simulator truth) | close | Rule-Based Heuristic -0.013, Linear-TS -0.008, Neural-TS +0.108, Offline CQL +0.053, Random -0.001 | good for Linear-TS/heuristic/random; over-estimates Neural-TS, CQL |
| Mandated outputs/ artifacts | all present | 0 missing (excluding screenshots) | met |

**14-day closed-loop KPIs (6,000 customers, common random numbers)**

| policy | conversion | net reward/user | net margin/user | incentive cost/user | opt-out | touches/user | conv lift vs blast | opt-out Δ vs blast |
|---|---|---|---|---|---|---|---|---|
| No-Touch (Holdout only) | 3.2% | 1.56 | 1.56 | 0.00 | 0.0% | 0.00 | -85.5% | -100% |
| Batch-and-Blast | 22.5% | -6.65 | 4.96 | 6.35 | 22.4% | 5.76 | +0.0% | +0% |
| Rule-Based Heuristic | 19.5% | 2.54 | 3.85 | 6.14 | 2.7% | 1.50 | -13.2% | -88% |
| Linear-TS (GPU) | 20.8% | 4.60 | 7.20 | 2.72 | 6.0% | 3.65 | -7.2% | -73% |
| Neural-TS (GPU) | 24.6% | 3.60 | 7.18 | 4.44 | 7.9% | 3.76 | +9.5% | -65% |
| Offline CQL (GPU) | 22.4% | 2.93 | 5.21 | 6.14 | 4.3% | 2.12 | -0.4% | -81% |
| Random (guardrailed) | 18.4% | 0.75 | 5.36 | 3.55 | 9.4% | 4.16 | -18.1% | -58% |
| Myopic Oracle (upper bound) | 33.3% | 7.86 | 10.10 | 5.88 | 5.7% | 3.52 | +48.3% | -75% |

### Worked customers (traced through every customer-level stage)

| id | archetype | industry | days dormant | LTV | margin | touches 7d | unopened | local hour | preferred channel |
|---|---|---|---|---|---|---|---|---|---|
| A | Lapsed hospitality VIP | hospitality | 420 | 1800 | 42% | 0 | 0 | 9 | email |
| B | Fatigued e-commerce bargain shopper | ecommerce | 330 | 260 | 30% | 3 | 5 | 15 | push |
| C | Long-dormant SMS-first shopper | ecommerce | 560 | 420 | 36% | 1 | 2 | 8 | sms |

### Stage 1 · Synthetic dormant-customer data & logging policy

A vectorised GPU simulator generates 14-day win-back trajectories for 9+ month dormant customers (e-commerce and hospitality) with seasonality, fatigue decay, price elasticity and opt-outs. A stochastic heuristic *logging policy* acts under the same guardrails and stores its true propensity.

**Stage metrics**

| metric | value |
|---|---|
| Users | 50,000 |
| Logged decisions | 585,437 |
| Touch rate | 34.0% |
| Users converting in 14d | 21.9% |
| Users opting out in 14d | 9.1% |
| Mean reward / decision | 0.120 |
| Min logged propensity | 0.0018 |
| Train / val / test users | 30,000 / 5,000 / 15,000 |

**Example 1: Simulated customer #15 (converted)**

| day | logged arm | π₀(a\|x) | touches7d / unopened | outcome | reward |
|---|---|---|---|---|---|
| 1 | email · tier1 · urgency · evening | 0.032 | 2/1 | no response | +0.00 |
| 2 | email · tier1 · social_proof · evening | 0.016 | 3/2 | no response | +0.00 |
| 3 | No-Touch Holdout | 1.000 | 4/3 | no response | +0.00 |
| 4 | No-Touch Holdout | 1.000 | 4/3 | no response | +0.00 |
| 5 | No-Touch Holdout | 1.000 | 4/3 | no response | +0.00 |
| 6 | No-Touch Holdout | 1.000 | 4/3 | no response | +0.00 |

_ecommerce, dormant 408 d, LTV 264, margin 46%, preferred channel push; the logging policy's propensity is stored with every decision._

**Example 2: Simulated customer #25 (opted out)**

| day | logged arm | π₀(a\|x) | touches7d / unopened | outcome | reward |
|---|---|---|---|---|---|
| 1 | sms · tier1 · nostalgia · afternoon | 0.012 | 1/1 | no response | +0.00 |
| 2 | email · tier4 · social_proof · evening | 0.042 | 2/2 | click | +0.50 |
| 3 | No-Touch Holdout | 0.478 | 3/0 | no response | +0.00 |
| 4 | email · none · content · evening | 0.008 | 3/0 | no response | +0.00 |
| 5 | No-Touch Holdout | 1.000 | 4/1 | no response | +0.00 |
| 6 | No-Touch Holdout | 1.000 | 4/1 | no response | +0.00 |

_hospitality, dormant 285 d, LTV 1010, margin 37%, preferred channel push; the logging policy's propensity is stored with every decision._

### Stage 2 · Feature engineering & factored representation φ(x, a)

Raw context becomes 19 engineered signals (recency decay, seasonal-window closeness, rolling touch counter, unopened streak, cyclical hour, elasticity, opt-ins). φ(x, a) concatenates x, the factored arm encoding z_a and the x ⊗ z_channel interaction.

**Stage metrics**

| metric | value |
|---|---|
| Context features \|x\| | 19 |
| Arm encoding \|z_a\| | 16 |
| Interaction block | 19×3 = 57 |
| φ dimension d | 92 |
| Arms (incl. holdout) | 181 |
| Reward scale (train std) | 7.91 |

**Example 1: A · Lapsed hospitality VIP**

| engineered feature | value |
|---|---|
| dormant_norm | 0.333 |
| log_ltv | 0.937 |
| gross_margin | 0.420 |
| sms_opt_in | 1.000 |
| push_opt_in | 1.000 |
| email_opt_in | 1.000 |
| hour_sin | 0.707 |
| hour_cos | -0.707 |
| season_delta | 0.133 |
| season_close | 0.670 |
| recency_decay | 0.472 |
| price_elasticity | 1.000 |
| pref_email | 1.000 |
| log_order_value | 1.019 |

_raw: 420 d dormant, LTV 1800, margin 42%, 0 touches/7d, unopened 0, hour 9_

**Example 2: B · Fatigued e-commerce bargain shopper**

| engineered feature | value |
|---|---|
| dormant_norm | 0.133 |
| log_ltv | 0.696 |
| gross_margin | 0.300 |
| touches_7d | 0.750 |
| unopened_streak | 0.833 |
| push_opt_in | 1.000 |
| email_opt_in | 1.000 |
| hour_sin | -0.707 |
| hour_cos | -0.707 |
| season_delta | 0.778 |
| season_close | 0.097 |
| recency_decay | 0.741 |
| price_elasticity | 1.000 |
| pref_push | 1.000 |
| log_order_value | 0.698 |

_raw: 330 d dormant, LTV 260, margin 30%, 3 touches/7d, unopened 5, hour 15_

**Example 3: C · Long-dormant SMS-first shopper**

| engineered feature | value |
|---|---|
| dormant_norm | 0.644 |
| log_ltv | 0.755 |
| gross_margin | 0.360 |
| touches_7d | 0.250 |
| unopened_streak | 0.333 |
| sms_opt_in | 1.000 |
| push_opt_in | 1.000 |
| email_opt_in | 1.000 |
| hour_sin | 0.866 |
| hour_cos | -0.500 |
| season_delta | -0.056 |
| season_close | 0.846 |
| recency_decay | 0.235 |
| price_elasticity | 1.000 |
| pref_sms | 1.000 |
| log_order_value | 0.777 |

_raw: 560 d dormant, LTV 420, margin 36%, 1 touches/7d, unopened 2, hour 8_

### Stage 3 · Deterministic action masking  A_t

Opt-in, frequency caps, quiet hours / elapsed send window, contribution-margin floor and fatigue streak are evaluated for all 180 touch arms at once; the holdout is always in A_t, so the set is never empty.

**Stage metrics**

| metric | value |
|---|---|
| Arm-context pairs blocked | 89.5% |
| Mean allowed touch arms | 18.8 / 180 |
| Contexts with holdout only | 53.2% |
| Rejected: opt in | 33.9% |
| Rejected: frequency cap | 43.0% |
| Rejected: quiet hours | 60.0% |
| Rejected: margin floor | 11.0% |
| Rejected: fatigue streak | 19.2% |
| Violation rate, learned policies | 0.00% |
| Violation rate, heuristic w/o layer | 24.0% |

| policy | violation rate |
|---|---|
| Batch-and-Blast | 47.59% |
| Rule-Based Heuristic | 0.00% |
| Linear-TS (GPU) | 0.00% |
| Neural-TS (GPU) | 0.00% |
| Offline CQL (GPU) | 0.00% |

**Example 1: A · Lapsed hospitality VIP**

| guardrail | touch arms violating |
|---|---|
| opt in | 0 |
| frequency cap | 0 |
| quiet hours | 20 |
| margin floor | 0 |
| fatigue streak | 0 |
| **allowed touch arms** | 160 |

_Masked groups: quiet_hours: 20 arms (e.g. sms · none · content · evening). The holdout arm is always allowed._

**Example 2: B · Fatigued e-commerce bargain shopper**

| guardrail | touch arms violating |
|---|---|
| opt in | 60 |
| frequency cap | 120 |
| quiet hours | 80 |
| margin floor | 36 |
| fatigue streak | 0 |
| **allowed touch arms** | 32 |

_Masked groups: opt_in+frequency_cap+quiet_hours: 32 arms (e.g. sms · none · content · morning); frequency_cap: 32 arms (e.g. push · none · content · afternoon); quiet_hours: 16 arms (e.g. email · none · content · morning). The holdout arm is always allowed._

**Example 3: C · Long-dormant SMS-first shopper**

| guardrail | touch arms violating |
|---|---|
| opt in | 0 |
| frequency cap | 0 |
| quiet hours | 20 |
| margin floor | 0 |
| fatigue streak | 0 |
| **allowed touch arms** | 160 |

_Masked groups: quiet_hours: 20 arms (e.g. sms · none · content · evening). The holdout arm is always allowed._

### Stage 4 · GPU model training

Rewards are sparse (≈1% conversion per decision), so validation R² for every reward model is near zero even though ranking signal exists (conversion AUC 0.87); this is why policies are judged by OPE and rollouts, not R². Linear-TS (batched float64 Cholesky posterior), Neural-TS (residual backbone + exact Bayesian last layer, bf16 AMP), CQL (14-step Q-learning with masked log-sum-exp) and GPU XGBoost nuisance models are all trained on the logged training users.

**Stage metrics**

| metric | value |
|---|---|
| Linear-TS val R² / fit time | 0.013 / 0.22s |
| Neural-TS val MSE (reward / train-std units) | 0.990 |
| Neural-TS train MSE / σ̂ / params | 0.957 / 0.999 / 79,745 |
| CQL val Bellman / conservative / mean Q | 0.562 / 1.466 / 1.23 |
| XGB reward val RMSE / R² | 8.06 / -0.032 |
| XGB conversion / opt-out val AUC | 0.874 / 0.642 |
| Propensity NLL est. vs true | 1.444 vs 1.413 |
| Peak VRAM / total train time | 460 MB / 100.8s |

| model | rows / epochs | seconds | device |
|---|---|---|---|
| Linear-TS | 350,619 rows | 0.22 | NVIDIA GeForce RTX 3090 |
| Neural-TS | 8 epochs | 13.71 | NVIDIA GeForce RTX 3090 |
| CQL | 30 epochs | 57.94 | NVIDIA GeForce RTX 3090 |
| XGBoost ×4 | see config | 27.34 | cuda |

**Example 1: A · Lapsed hospitality VIP: top arms by posterior mean**

| model | arm | mean reward | posterior std |
|---|---|---|---|
| Linear-TS | sms · tier2 · social_proof · morning | 5.43 | 0.32 |
| Linear-TS | sms · tier2 · content · morning | 5.28 | 0.32 |
| Linear-TS | sms · tier1 · social_proof · morning | 5.25 | 0.32 |
| Linear-TS | No-Touch Holdout | 0.35 | 0.06 |
| Neural-TS | sms · none · social_proof · morning | 29.18 | 0.23 |
| Neural-TS | email · none · social_proof · morning | 28.07 | 0.20 |
| Neural-TS | push · none · social_proof · morning | 27.20 | 0.23 |
| Neural-TS | No-Touch Holdout | 0.88 | 0.10 |

_Posterior draws are what Thompson sampling argmaxes over the allowed set; the holdout row is the do-nothing value._

**Example 2: B · Fatigued e-commerce bargain shopper: top arms by posterior mean**

| model | arm | mean reward | posterior std |
|---|---|---|---|
| Linear-TS | No-Touch Holdout | 0.02 | 0.03 |
| Linear-TS | email · tier2 · social_proof · afternoon | -2.14 | 0.08 |
| Linear-TS | email · tier2 · content · afternoon | -2.29 | 0.08 |
| Neural-TS | No-Touch Holdout | 0.17 | 0.01 |
| Neural-TS | email · none · nostalgia · afternoon | 0.09 | 0.03 |
| Neural-TS | email · tier2 · nostalgia · afternoon | -0.07 | 0.03 |

_Posterior draws are what Thompson sampling argmaxes over the allowed set; the holdout row is the do-nothing value._

**Example 3: C · Long-dormant SMS-first shopper: top arms by posterior mean**

| model | arm | mean reward | posterior std |
|---|---|---|---|
| Linear-TS | email · tier2 · social_proof · morning | 2.13 | 0.09 |
| Linear-TS | email · tier2 · content · morning | 1.97 | 0.09 |
| Linear-TS | email · tier1 · social_proof · morning | 1.94 | 0.09 |
| Linear-TS | No-Touch Holdout | 0.15 | 0.05 |
| Neural-TS | sms · tier1 · urgency · morning | 1.60 | 0.05 |
| Neural-TS | sms · tier3 · urgency · morning | 1.55 | 0.06 |
| Neural-TS | sms · tier2 · urgency · morning | 1.40 | 0.05 |
| Neural-TS | No-Touch Holdout | -0.36 | 0.02 |

_Posterior draws are what Thompson sampling argmaxes over the allowed set; the holdout row is the do-nothing value._

### Stage 5 · Real-time decision: mask → sample → propensity

The engine masks, draws one posterior sample (or Q-argmax), explores with ε inside A_t and returns the arm, masked reasons, clipped propensity and expected net reward within the 25 ms SLA.

**Stage metrics**

| metric | value |
|---|---|
| Linear-TS mean (estimate − truth), 3 customers | -6.93 |
| Neural-TS mean (estimate − truth), 3 customers | +5.06 |
| CQL mean (estimate − truth), 3 customers | +18.51 |
| Linear-TS GPU P50 / P95 / P99 ms | 2.3 / 2.8 / 3.2 |
| Neural-TS GPU P50 / P95 / P99 ms | 5.6 / 6.5 / 7.9 |
| CQL GPU P50 / P95 / P99 ms | 2.2 / 2.7 / 3.0 |
| CPU Neural-TS P50 / P99 ms | 2.8 / 13.4 |
| SLA (<25 ms) passed on GPU P99 | yes |

**Example 1: A · Lapsed hospitality VIP**

| policy | selected arm | propensity | model estimate | simulator truth | allowed arms | latency ms |
|---|---|---|---|---|---|---|
| Linear-TS | email · tier2 · social_proof · morning | 0.060 | 4.91 | 26.60 | 161 | 2.6 |
| Neural-TS | sms · none · social_proof · morning | 0.950 | 29.18 | 14.01 | 161 | 6.1 |
| CQL | email · tier2 · nostalgia · morning | 0.950 | 38.46 | 27.10 | 161 | 2.7 |

_Propensity = (1−ε)·P(argmax) + ε/|A_t|, clipped at 0.01. Model estimate = posterior mean (Q-value for CQL); simulator truth = true expected net reward of that arm for an average-taste customer with this profile. CQL reports a 14-day discounted return, so it is not comparable with the one-step truth._

**Example 2: B · Fatigued e-commerce bargain shopper**

| policy | selected arm | propensity | model estimate | simulator truth | allowed arms | latency ms |
|---|---|---|---|---|---|---|
| Linear-TS | No-Touch Holdout | 0.952 | 0.02 | 0.04 | 33 | 2.8 |
| Neural-TS | No-Touch Holdout | 0.952 | 0.17 | 0.04 | 33 | 6.2 |
| CQL | No-Touch Holdout | 0.952 | 8.97 | 0.04 | 33 | 2.7 |

_Propensity = (1−ε)·P(argmax) + ε/|A_t|, clipped at 0.01. Model estimate = posterior mean (Q-value for CQL); simulator truth = true expected net reward of that arm for an average-taste customer with this profile. CQL reports a 14-day discounted return, so it is not comparable with the one-step truth._

**Example 3: C · Long-dormant SMS-first shopper**

| policy | selected arm | propensity | model estimate | simulator truth | allowed arms | latency ms |
|---|---|---|---|---|---|---|
| Linear-TS | email · tier2 · social_proof · morning | 0.891 | 2.12 | 1.20 | 161 | 2.8 |
| Neural-TS | sms · tier1 · urgency · morning | 0.861 | 1.60 | 1.74 | 161 | 6.0 |
| CQL | No-Touch Holdout | 0.950 | 35.35 | 0.10 | 161 | 2.5 |

_Propensity = (1−ε)·P(argmax) + ε/|A_t|, clipped at 0.01. Model estimate = posterior mean (Q-value for CQL); simulator truth = true expected net reward of that arm for an average-taste customer with this profile. CQL reports a 14-day discounted return, so it is not comparable with the one-step truth._

### Stage 6 · Local Qwen3-VL-30B-A3B copy & decision diagnostics

The chosen (channel, offer, theme, window) arm and the customer context ground a personalised subject/body; a second prompt explains the decision using only pre-computed guardrail facts. Offline → deterministic template, logged as a fallback.

**Stage metrics**

| metric | value |
|---|---|
| LLM calls logged | 129 |
| Served by Qwen3-VL | 129 |
| Template fallbacks | 0 |
| Mean latency · persona_enrichment | 3399 ms |
| Mean latency · copy_generation | 2147 ms |
| Mean latency · decision_diagnostics | 3232 ms |

**Example 1: A · Lapsed hospitality VIP**

| field | value |
|---|---|
| arm | sms · none · social_proof · morning |
| subject | You're missed! |
| body | Guests love staying at our hotel—join them! No offer, just great service & comfort. Ready to book? |
| copy source | qwen3-vl-30b-a3b-instruct |
| explanation | The SMS arm was selected because it had the highest expected net reward of 29.18, outperforming runner-up arms like email and push. Its high propensity score of 0.95 indicates strong user engagement likelihood, making it the most effective choice among non-holdout options. The decision aligns with performance metrics without violating any guardrails, as no discount tier was removed by margin floor constraints. |
| explanation source | qwen3-vl-30b-a3b-instruct |

**Example 2: B · Fatigued e-commerce bargain shopper**

| field | value |
|---|---|
| arm | No-Touch Holdout |
| subject | — |
| body | No-Touch holdout: nothing is sent. |
| copy source | none |
| explanation | The No-Touch Holdout arm was selected because it had the highest expected net reward of 0.173 among the remaining arms after applying all guardrails, and its high propensity of 0.95 indicates strong user engagement potential while staying within operational constraints. |
| explanation source | qwen3-vl-30b-a3b-instruct |

**Example 3: C · Long-dormant SMS-first shopper**

| field | value |
|---|---|
| arm | sms · tier1 · urgency · morning |
| subject | Last call: your offer ends soon |
| body | Your 5% discount expires soon! Don't miss out—shop now before it's gone. 🚀 |
| copy source | qwen3-vl-30b-a3b-instruct |
| explanation | The sms\|tier1\|urgency\|morning arm was selected because it had the highest expected net reward of 1.599, with a high propensity of 0.802, and outperformed runner-up arms including sms\|tier3\|urgency\|morning and sms\|tier2\|urgency\|morning. No discount tier arms were removed by the margin floor guardrail, and while the quiet hours guardrail eliminated 20 arms, this arm remained within acceptable constraints. |
| explanation source | qwen3-vl-30b-a3b-instruct |

### Stage 7 · Delayed-reward online update (/api/v1/feedback)

A reward event is converted to R_t with the spec's formula and applied as a rank-1 update B ← B + φφᵀ, b ← b + φR, then the Cholesky factor and posterior mean are refreshed on the GPU and the checkpoint is written to outputs/models/.

**Stage metrics**

| metric | value |
|---|---|
| Linear-TS online updates so far | 350623 |
| Neural-TS last-layer online updates | 0 |
| Rank-1 update + refresh (GPU) | 0.7 ms |
| λ_unsub / γ_engage / pLTV fraction | 0.15 / 0.5 / 0.5 |

**Example 1: A · Lapsed hospitality VIP: conversion event**

| field | value |
|---|---|
| event | books after the email (converts, high-LTV margin) |
| arm updated | sms · tier2 · social_proof · morning |
| observed R (spec formula) | +142.80 |
| gross margin / offer cost / channel cost | 189.0 / 45.0 / 1.2 |
| pLTV penalty | 135.0 if opt-out |
| posterior mean of arm: before → after | 5.431 → 5.982 |
| posterior std of arm: before → after | 0.301 → 0.300 |
| ‖Δθ̂‖₂ | 0.14806 |

_Applied to a copy of the posterior so the demo does not alter the served model._

**Example 2: C · Long-dormant SMS-first shopper: opt-out event**

| field | value |
|---|---|
| event | opts out of the channel (permanent unsubscribe) |
| arm updated | push · tier2 · social_proof · morning |
| observed R (spec formula) | -31.50 |
| gross margin / offer cost / channel cost | 0.0 / 10.5 / 0.3 |
| pLTV penalty | 31.5 if opt-out |
| posterior mean of arm: before → after | 1.922 → 1.892 |
| posterior std of arm: before → after | 0.143 → 0.143 |
| ‖Δθ̂‖₂ | 0.00264 |

_Applied to a copy of the posterior so the demo does not alter the served model._

### Stage 8 · Off-policy evaluation: SNIPS, DM, Doubly Robust

Held-out logged decisions are re-weighted by clipped π_e/π₀; the GPU XGBoost μ̂ supplies the direct-method and DR baseline term; CIs come from a user-clustered bootstrap.

**Stage metrics**

| metric | value |
|---|---|
| Held-out decisions | 60,000 |
| Bootstrap resamples | 1000 |
| Weight clip c_max | 20.0 |
| Oracle one-step value | 0.843 |
| Mean \|DR − truth\| | 0.031 |
| Largest DR error | Neural-TS (GPU) (0.108) |

| policy | IPS | SNIPS | DM | DR [95% CI] | truth | ESS |
|---|---|---|---|---|---|---|
| Logging policy (pi_0) | 0.127 | 0.127 | 0.201 | 0.128 [0.065, 0.188] | 0.127 | 60,000 |
| Rule-Based Heuristic | 0.136 | 0.137 | 0.249 | 0.149 [0.112, 0.187] | 0.161 | 18,199 |
| Linear-TS (GPU) | 0.235 | 0.275 | 0.585 | 0.518 [0.388, 0.644] | 0.526 | 10,970 |
| Neural-TS (GPU) | 0.328 | 0.385 | 0.561 | 0.517 [0.312, 0.737] | 0.409 | 9,663 |
| Offline CQL (GPU) | 0.258 | 0.263 | 0.301 | 0.283 [0.168, 0.452] | 0.230 | 17,791 |
| Random (guardrailed) | 0.043 | 0.043 | 0.130 | 0.041 [-0.047, 0.123] | 0.042 | 47,138 |

**Example 1: Worked row: a decision that converted (user 4082, day 1)**

| quantity | value |
|---|---|
| logged arm | email · tier3 · urgency · evening |
| π₀(a\|x) logged | 0.0793 |
| π_e(a\|x) Neural-TS | 0.8336 |
| weight w = min(c_max, π_e/π₀) | 10.507 |
| observed reward R | +14.18 |
| μ̂(x, a_logged) | +4.056 |
| IPS term  w·R | +149.031 |
| DM term  Σ π_e μ̂ | +3.999 |
| DR correction  w·(R − μ̂) | +106.414 |
| DR term  DM + correction | +110.413 |

_Averaged over all held-out rows (and bootstrapped over users), these terms give the policy-value estimates below._

**Example 2: Worked row: a decision that triggered an opt-out (user 4668, day 1)**

| quantity | value |
|---|---|
| logged arm | sms · tier1 · urgency · afternoon |
| π₀(a\|x) logged | 0.0210 |
| π_e(a\|x) Neural-TS | 0.9510 |
| weight w = min(c_max, π_e/π₀) | 20.000 |
| observed reward R | -26.37 |
| μ̂(x, a_logged) | -0.977 |
| IPS term  w·R | -527.313 |
| DM term  Σ π_e μ̂ | -0.946 |
| DR correction  w·(R − μ̂) | -507.778 |
| DR term  DM + correction | -508.724 |

_Averaged over all held-out rows (and bootstrapped over users), these terms give the policy-value estimates below._

### Stage 9 · Closed-loop 14-day rollouts (sequential value)

Policies are run for 14 daily decisions on the ground-truth simulator (fatigue state updates after every touch). This is where CQL's sequencing — content first, incentive later, back-off when fatigue rises — shows up and where Batch-and-Blast loses money to opt-outs.

**Stage metrics**

| metric | value |
|---|---|
| 6,000-user cohort · Batch-and-Blast | conv 22.5% · net -6.65 · opt-out 22.4% |
| 6,000-user cohort · Rule-Based Heuristic | conv 19.5% · net 2.54 · opt-out 2.7% |
| 6,000-user cohort · Linear-TS (GPU) | conv 20.8% · net 4.60 · opt-out 6.0% |
| 6,000-user cohort · Neural-TS (GPU) | conv 24.6% · net 3.60 · opt-out 7.9% |
| 6,000-user cohort · Offline CQL (GPU) | conv 22.4% · net 2.93 · opt-out 4.3% |
| 6,000-user cohort · Myopic Oracle (upper bound) | conv 33.3% · net 7.86 · opt-out 5.7% |

**Example 1: A · Lapsed hospitality VIP (300 replicate customers, common random numbers)**

| policy | conversion | net reward / user | opt-out | touches / user | incentive cost / user |
|---|---|---|---|---|---|
| Batch-and-Blast | 78.0% | 69.64 | 5.7% | 3.72 | 69.90 |
| Linear-TS | 52.3% | 62.02 | 9.3% | 5.35 | 24.83 |
| Neural-TS | 53.0% | 57.75 | 7.3% | 5.70 | 32.10 |
| CQL | 59.7% | 61.94 | 5.0% | 3.22 | 44.25 |

_Batch-and-Blast replicate #0: 14 active days, 7 touches, first content-only touch day —, first incentive day 1, 7 holdout days | CQL replicate #0: 2 active days, 2 touches, first content-only touch day —, first incentive day 1, 0 holdout days_

**Example 2: B · Fatigued e-commerce bargain shopper (300 replicate customers, common random numbers)**

| policy | conversion | net reward / user | opt-out | touches / user | incentive cost / user |
|---|---|---|---|---|---|
| Batch-and-Blast | 4.7% | -10.30 | 42.3% | 6.60 | 0.48 |
| Linear-TS | 3.3% | 0.29 | 1.7% | 0.56 | 0.03 |
| Neural-TS | 3.7% | 0.55 | 0.7% | 0.57 | 0.02 |
| CQL | 3.3% | 0.16 | 2.3% | 0.55 | 0.02 |

_Batch-and-Blast replicate #0: 14 active days, 7 touches, first content-only touch day —, first incentive day 1, 7 holdout days | CQL replicate #0: 14 active days, 1 touches, first content-only touch day —, first incentive day 10, 13 holdout days_

**Example 3: C · Long-dormant SMS-first shopper (300 replicate customers, common random numbers)**

| policy | conversion | net reward / user | opt-out | touches / user | incentive cost / user |
|---|---|---|---|---|---|
| Batch-and-Blast | 29.7% | -2.17 | 18.7% | 5.74 | 6.02 |
| Linear-TS | 16.0% | 2.12 | 7.3% | 4.37 | 1.59 |
| Neural-TS | 23.7% | 1.40 | 13.3% | 4.39 | 3.34 |
| CQL | 14.0% | 2.40 | 7.0% | 2.48 | 0.70 |

_Batch-and-Blast replicate #0: 14 active days, 7 touches, first content-only touch day —, first incentive day 1, 7 holdout days | CQL replicate #0: 14 active days, 3 touches, first content-only touch day 4, first incentive day 10, 11 holdout days_

![End-to-end flow tab](outputs/screenshots/streamlit_tab6_end_to_end_flow.png)
<!-- FLOW:END -->

## Results (50,000 users, 585k logged decisions, 6,000 held-out simulated customers)

### Closed-loop 14-day KPIs (`policy_kpi_comparison.csv`, common random numbers)

| Policy | Conv. rate | Net reward / user | Net margin / user | Incentive cost / user | Opt-out rate | Touches / user |
|---|---|---|---|---|---|---|
| No-Touch (holdout only) | 3.2% | 1.56 | 1.56 | 0.00 | 0.0% | 0.0 |
| Batch-and-Blast | 22.5% | **−6.65** | 4.96 | 6.35 | **22.4%** | 5.8 |
| Rule-Based Heuristic | 19.5% | 2.54 | 3.85 | 6.14 | 2.7% | 1.5 |
| **Linear-TS (GPU)** | 20.8% | **4.59** | 7.20 | 2.72 | 6.0% | 3.6 |
| **Neural-TS (GPU)** | **24.6%** | 3.60 | 7.19 | 4.44 | 7.9% | 3.8 |
| **Offline CQL (GPU)** | 22.4% | 2.93 | 5.21 | 6.14 | 4.3% | 2.1 |
| Random (guardrailed) | 18.4% | 0.76 | 5.36 | 3.55 | 9.4% | 4.2 |
| Myopic oracle (upper bound) | 33.3% | 7.86 | 10.10 | 5.88 | 5.7% | 3.5 |

Reading it against the brief's targets (conversion lift +10–20%, opt-out −30%), relative to Batch-and-Blast:

* **Opt-out: −65% to −81%** for the three learned policies (target −30%: met, because Batch-and-Blast ignores caps and fatigue).
* **Conversion: Neural-TS +9.5%** (just under the +10% bottom of the range), Linear-TS −7.2%, CQL −0.4%. Versus the rule-based heuristic the learned policies reach +7% (Linear-TS), **+26% (Neural-TS)** and +15% (CQL). The learned policies mostly win on *net reward*, not on raw conversions: Batch-and-Blast converts about as many customers but burns 22% of them and loses money after opt-out costs.
* **Holdout is a strong baseline** (net reward 1.56 beats Blast and Random and is within one point of the heuristic): in this world most touches do not pay for the opt-out risk, which is exactly what the No-Touch arm and the margin/fatigue guardrails are for.
* There is real headroom to the oracle (7.86); with ~1% conversion per decision, rewards are sparse and the learners recover 37–58% of it (CQL 2.93, Neural-TS 3.60, Linear-TS 4.59 of 7.86).
* Neural-TS did **not** beat Linear-TS on net reward; flexible models overfit the sparse reward (we shortened training to 8 epochs for this reason).

### Off-policy evaluation (`ope_evaluation_summary.json`, 60k held-out decisions, user-clustered bootstrap)

Per-decision expected net reward; the last column is the simulator ground truth.

| Policy | IPS | SNIPS | DM | **DR** | Truth |
|---|---|---|---|---|---|
| Logging policy π₀ | 0.127 | 0.127 | 0.201 | 0.128 | 0.127 |
| Rule-Based Heuristic | 0.136 | 0.137 | 0.249 | 0.149 | 0.161 |
| Linear-TS | 0.235 | 0.275 | 0.585 | 0.518 | 0.526 |
| Neural-TS | 0.328 | 0.385 | 0.561 | 0.517 | 0.409 |
| Offline CQL | 0.258 | 0.263 | 0.301 | 0.283 | 0.230 |
| Random (guardrailed) | 0.043 | 0.043 | 0.130 | 0.041 | 0.042 |

DR tracks the truth for the heuristic, Linear-TS and random policies; DM is biased upwards (the XGBoost reward model over-estimates arms the data barely covers); IPS/SNIPS are unbiased but noisy when the target policy concentrates mass (effective sample size 9.7k–18k of 60k). DR **over-estimates Neural-TS (0.517 vs 0.409) and CQL (0.283 vs 0.230)**; the CIs in `ope_policy_comparison_ci.png` are wide for these policies. OPE ranks policies correctly at the top (Linear-TS/Neural-TS ≫ heuristic ≫ random) but should be read with its CI. OPE measures one-step value; CQL's sequential benefit is only visible in the rollouts above.

### Guardrails (`guardrail_audit_stats.json`)

Rejection rate per (context, touch arm) pair: quiet hours/elapsed window 60%, frequency cap 43%, opt-in 34%, fatigue streak 19%, margin floor 11%. On average 18.8 of 180 touch arms survive; 53% of contexts allow *only* the holdout. The learned policies' **violation rate is 0.0%**; the rule-based heuristic without the masking layer would violate a rule in 24% of decisions (13.7% margin floor, 12.5% quiet hours, 9.2% opt-in).

### Decision latency (`inference_latency_bench.json`, ms, single request, 300 calls)

| Policy | GPU P50 / P95 / P99 | CPU P50 / P95 / P99 |
|---|---|---|
| Linear-TS | 3.3 / 4.5 / 4.7 | 1.6 / 3.1 / 3.5 |
| Neural-TS | 5.9 / 8.7 / 13.0 | 3.5 / 6.0 / 6.5 |
| CQL | 3.0 / 4.4 / 5.3 | 1.0 / 2.2 / 2.3 |

All policies meet the 25 ms SLA at P99. For **single-customer** requests this small the CPU is actually faster (kernel-launch and sync overhead); the GPU pays off for batch work (training in seconds, 6,000-customer × 14-day rollouts, 60k × 181 OPE matrices).

## API

Swagger UI: `http://127.0.0.1:5057/apidocs/`.

```bash
curl -s localhost:5057/health

curl -s -X POST localhost:5057/api/v1/decide -H 'Content-Type: application/json' -d '{
  "user_id": "u-1001", "days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4,
  "touches_last_7d": 1, "unopened_streak": 1, "sms_opt_in": true, "local_hour": 9,
  "seasonality_delta_days": 10, "preferred_channel": "email", "policy": "neural_ts", "include_copy": true}'

curl -s -X POST localhost:5057/api/v1/feedback -H 'Content-Type: application/json' -d '{
  "user_id": "u-1001", "arm_id": 28, "converted": true, "gross_margin": 40, "opted_out": false, "clicked": true}'

curl -s -X POST localhost:5057/api/v1/evaluate_ope -H 'Content-Type: application/json' -d '{"policies": ["heuristic","linear_ts","neural_ts","cql"], "n_bootstrap": 300}'
curl -s -X POST localhost:5057/api/v1/generate_copy -H 'Content-Type: application/json' -d '{"days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4}'
```

`/decide` returns `selected_arm`, `masked_arms` (with reasons), `masked_summary`, `propensity` (clipped), `expected_net_reward`, `latency_ms`, `sla_ok` and, on request, `creative` / `explanation`. `days_dormant`, `historical_ltv` and `gross_margin_rate` are required; invalid input yields HTTP 422. `/feedback` needs the user's cached decision (or an explicit `context`) and updates the Linear-TS posterior and Neural-TS last layer, then checkpoints to `outputs/models/`.
Every call is appended to `outputs/logs/api_requests.jsonl`; LLM prompts/responses (and fallbacks) to `outputs/logs/llm_generation.jsonl`.

## Streamlit workbench

1. **Live NBA decision** – profile sliders, arm-availability map with exact violations, guardrail breakdown, Thompson posterior reward distributions, live Qwen3-VL copy and explanation.
2. **14-day CQL journey** – Batch-and-Blast vs Neural-TS vs CQL on one customer: day-by-day arms, fatigue and outcomes, plus 300-replicate KPIs.
3. **OPE & policy comparison** – SNIPS/DM/DR with CIs and ground truth, KPI table, Pareto chart, live OPE button.
4. **Artifacts & GPU telemetry** – gallery of all plots/feature charts, metric tables, log tails, live VRAM and latency probe.
5. **Math & architecture** – rendered LaTeX for all 7 components, artifact manifest, in-process API explorer.
6. **End-to-end flow** – overall scorecard and charts, then nine stages (data → features → masking → training → decision → LLM copy → feedback → OPE → rollouts), each with its own metrics and 2–3 worked examples drawn from the real run (`src/flow_report.py`, `ui/flow_tab.py`).

## Mathematics (summary; full derivations in `MATHEMATICAL_FORMULATION.md`)

Factored representation: $\phi(\mathbf{x}_t,a)=[\mathbf{x}_t\,|\,\mathbf{z}_a\,|\,\mathrm{vec}(\mathbf{x}_t\otimes\mathbf{z}_{\mathrm{channel}(a)})]\in\mathbb{R}^{92}$, with $a=0$ the holdout.

Reward:
$$R_t=\mathbb{I}(\text{Convert}_t)\big(M_t-C_{\text{offer}}(a_t)-C_{\text{channel}}(a_t)\big)-\lambda_{\text{unsub}}\mathbb{I}(\text{OptOut}_t)\widehat{\text{pLTV}}_t+\gamma_{\text{engage}}\mathbb{I}(\text{Click}_t\wedge\neg\text{Convert}_t)$$

Masking and propensity:
$$\mathcal{A}_t=\{a\mid\text{Cap}=1\wedge\text{OptIn}=1\wedge\text{QuietHrs}=1\wedge\mathbb{E}[M_t-C_{\text{offer}}(a)\mid\mathbf{x}_t]\ge\tau_{\text{margin}}\}\cup\{a_{\text{holdout}}\},\quad
p(a_t|\mathbf{x}_t)=(1-\epsilon)\mathbb{P}_\pi(a_t=\arg\max_{\mathcal{A}_t}\tilde r_{t,a})+\tfrac{\epsilon}{|\mathcal{A}_t|}$$

Linear TS: $\mathbf{B}_t=\lambda\mathbf{I}+\sum_{s<t}\phi_s\phi_s^\top$, $\hat\theta_t=\mathbf{B}_t^{-1}\sum_{s<t}\phi_sR_s$, $\tilde\theta_t=\hat\theta_t+v\mathbf{L}_t^{-\top}\boldsymbol\xi$ with $\mathbf{B}_t=\mathbf{L}_t\mathbf{L}_t^\top$.

Neural TS: backbone $h_\psi(\mathbf{x},\mathbf{z}_a)\in\mathbb{R}^m$ with exact Bayesian linear posterior $(\mathbf{B}_{\text{last}},\hat\theta_{\text{last}})$ on $[h_\psi;1]$.

CQL:
$$\min_\theta\ \alpha\Big(\mathbb{E}_{s}\big[\log\!\!\sum_{a\in\mathcal{A}(s)}\!e^{Q_\theta(s,a)}\big]-\mathbb{E}_{(s,a)}[Q_\theta(s,a)]\Big)+\tfrac12\mathbb{E}\big[(Q_\theta(s,a)-\mathcal{B}^\pi Q_{\bar\theta}(s,a))^2\big]$$

OPE: $\hat V_{\text{SNIPS}}=\frac{\sum_iw_iR_i}{\sum_iw_i}$, $w_i=\min(c_{\max},\pi_e/\pi_0)$; $\hat V_{\text{DR}}=\frac1N\sum_i\big[\sum_a\pi_e(a|\mathbf{x}_i)\hat\mu(\mathbf{x}_i,a)+w_i(R_i-\hat\mu(\mathbf{x}_i,a_i))\big]$.

## Design notes and limitations

* **Simulator, not production data.** `synthetic_generator.py` contains the hidden response model (seasonality, fatigue decay, price elasticity, channel/theme/window effects, opt-outs). A conversion's `delay_days` is recorded for attribution but does not postpone the trajectory's termination. Constants (e.g. $\lambda_{\text{unsub}}=0.15$, 1% base conversion) were chosen so touches are sometimes, but not always, worth sending.
* **Rewards are sparse**; the simple Linear-TS is the strongest policy by net reward, Neural-TS by conversions. Online cold-start regret curves are still near-linear after 30k decisions (see `MATHEMATICAL_FORMULATION.md` §8).
* **OPE scope**: per-decision value on the logged state distribution, user-clustered CIs; DR is biased when the reward model is poor on weakly covered arms (visible for Neural-TS and CQL).
* **Feedback checkpoints overwrite `outputs/models/*.pt`**; the API tests snapshot and restore them. `run_e2e.py` itself sends two feedback events at the end, so the saved posteriors carry 2 online updates beyond the offline fit.
* Quiet hours: a send window is blocked if it overlaps the channel's quiet hours *or* has already ended at the customer's local hour.
