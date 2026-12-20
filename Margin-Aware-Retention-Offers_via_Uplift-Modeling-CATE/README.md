# Margin-Aware Retention Offers via Causal Uplift Modeling (CATE)

GPU-accelerated causal-ML system that decides **who should receive a retention discount** by estimating the
**Conditional Average Treatment Effect on net contribution margin**, then enforcing economic guardrails
(lower confidence bound, margin floor, ghost holdout). Includes a Flask REST API with Swagger, a 6-tab Streamlit app (including an end-to-end flow tab),
and an optional local **Qwen3-VL-30B-A3B-Instruct** copywriter / compliance auditor with offline fallbacks.

> **Everything here runs on synthetic data** with known ground-truth effects, so model recovery can be verified.
> Numbers below are properties of that simulation, not forecasts for a real business. See [Limitations](#limitations-and-honest-caveats).

---

## 1. Business problem and economic intuition

A blanket 20% renewal discount pays *everyone*, including customers who would have renewed anyway.

| Archetype | Share | Baseline renewal | Effect of offer on renewal τ_R | Effect on net margin | Right action |
|---|---|---|---|---|---|
| **Persuadable** | ~25% | moderate (0.28–0.55) | **+0.18 … +0.35** | positive when τ_R is large and margin is high | Offer |
| **Sure Thing** | ~35% | > 0.80 | ≈ 0 | **strongly negative** (pays the discount to every renewer) | Suppress |
| **Lost Cause** | ~28% | low (< 0.35) | ≈ 0 | small negative | Suppress |
| **Sleeping Dog** | ~12% | moderate | **−0.15 … −0.05** (offer triggers unsubscribes) | very negative | Suppress |

The key identity: the discount cost is paid by **all redeemers**, not only the incremental ones,
so a tiny lift on a 95%-baseline customer loses money.

---

## 2. Architecture

```mermaid
flowchart LR
  subgraph DATA[Data]
    G[synthetic_generator<br/>50k customers, 4 archetypes<br/>80% confounded observational + 20% RCT] --> F[feature_engineering<br/>10 features]
    G --> GT[(ground_truth.parquet<br/>evaluation only)]
  end
  subgraph TRAIN[Training - observational split]
    F --> N[Nuisance: P0 baseline, mu0/mu1<br/>XGBoost CUDA]
    F --> D[DragonNet / TARNet<br/>PyTorch CUDA, bf16 AMP, ensemble + MC-dropout]
    F --> M[X-Learner, DR-Learner<br/>XGBoost CUDA, bootstrap CIs]
    F --> C[CausalForestDML<br/>XGBoost CUDA nuisances]
  end
  subgraph EVAL[Evaluation - RCT cohort]
    D & M & C --> B[benchmark: AUUC, Qini, deciles,<br/>IPS + DR-OPE, GPU bootstrap]
    N --> B
    GT -.recovery check only.-> B
    B --> S{{select best on RCT-validation<br/>DR-OPE value of pi*}}
  end
  S --> R[(outputs/models, metrics, plots)]
  R --> SVC[ScoringService]
  SVC --> POL[guardrails.py<br/>quadrant, ENL, LCB, margin floor, ghost holdout]
  POL --> API[Flask API + Swagger]
  POL --> UI[Streamlit 6 tabs]
  LLM[(Qwen3-VL local server<br/>OpenAI-compatible)] <--> COPY[llm_copywriter<br/>copy + compliance audit<br/>template fallback]
  POL --> COPY
  COPY --> API
  COPY --> UI
```

### Decision guardrail flow

```mermaid
flowchart TD
  X[Customer features x, offer depth d] --> M[tau_R, P0, tau_std from model]
  M --> Q[Compose tau_margin = tau_R*(M-C) - P0*C<br/>LCB = tau_margin - z*|M-C|*std]
  Q --> A{tau_margin > 0?}
  A -- no --> S1[SUPPRESS: NEGATIVE_NET_LIFT]
  A -- yes --> B{LCB > tau_min?}
  B -- no --> S2[SUPPRESS: LCB_BELOW_THRESHOLD]
  B -- yes --> C{(M-C) >= floor * G?}
  C -- no --> S3[SUPPRESS: MARGIN_FLOOR_BREACH]
  C -- yes --> H{SHA-256 ghost bucket < 5%?}
  H -- yes --> S4[SUPPRESS: GHOST_HOLDOUT<br/>logged to holdout_audit.jsonl]
  H -- no --> OK[SEND_OFFER]
  OK --> L{Persuadable?}
  L -- yes --> CP[LLM copy for the exact approved offer<br/>regex + LLM compliance audit]
```

Quadrant labels (Persuadable / Sure Thing / Lost Cause / Sleeping Dog) are assigned from τ_R and P0 using thresholds in `configs/config.yaml`
and are attached to every decision as explanation; the **send/suppress decision is the economic rule π\***.

---

## 3. Repository layout

```
configs/config.yaml            hyper-parameters, discount tiers, margin floor, LCB alpha, holdout %, quadrant thresholds
src/utils/                     gpu_utils (CUDA, seeding, XGB CPU-serving switch), logger (JSONL), math_formulas (single source of equations), config
src/data/                      synthetic_generator.py, feature_engineering.py
src/models/                    dragonnet_cuda.py, meta_learners_gpu.py, trainer.py
src/evaluation/                uplift_metrics.py (Qini/AUUC/deciles/IPS/DR-OPE/bootstrap), visualizer.py (300 DPI)
src/policy/                    guardrails.py, llm_copywriter.py, service.py (shared by API + UI)
src/api/app.py                 Flask + Flasgger
src/ui/streamlit_app.py        6-tab dashboard
src/ui/flow_tab.py             tab 6: end-to-end flow, per-stage metrics and worked examples
tests/                         test_math_and_models.py (20 tests), verify_e2e_playwright.py
run_e2e.sh / run_e2e.ps1       full pipeline, from data to Playwright screenshots
outputs/{data,models,feature_viz,plots,metrics,screenshots,logs}
```

---

## 4. Setup

Tested on Windows 11, Python 3.12, RTX 3090, **PyTorch 2.15 + CUDA 13.2**, XGBoost 3.4.1, EconML 0.17.

```bash
conda create -n causal-gpu python=3.12 -y && conda activate causal-gpu      # or: python -m venv .venv
pip install torch --index-url https://download.pytorch.org/whl/cu132        # use the newest CUDA wheel available to you
pip install -r requirements.txt
python -m playwright install chromium
cp .env.example .env
```

Without a GPU everything still runs (XGBoost `device="cpu"`, torch on CPU); training is slower.

### Local Qwen3-VL (optional)
Serve `qwen3-vl-30b-a3b-instruct` with any OpenAI-compatible server (LM Studio default port 1234, vLLM default 8000) and set in `.env`:
```
LOCAL_LLM_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct
```
If the server is down, copy generation falls back to templates, banner audit reports `passed: null`, and nothing fails.

### Run everything
```bash
./run_e2e.sh            # ~5.5 min on an RTX 3090 (FAST=1 ./run_e2e.sh for a smoke run)
# Windows PowerShell:  .\run_e2e.ps1
```
Steps: env check → data → features → train → evaluate/plots → pytest → launch API (:5055) + UI (:8611) → Playwright over all 6 tabs → shutdown (only the processes the script started).

Manual: `python -m src.api.app` · `streamlit run src/ui/streamlit_app.py --server.port 8611` · Swagger UI at `http://127.0.0.1:5055/apidocs`.

---

## 5. Mathematical appendix

Notation: $R$ renewal, $T$ offer, $M(x)$ gross margin per renewal *before* the incentive, $G(x)$ gross basket revenue,
$C(x)=d\cdot G(x)$ incentive cost at discount depth $d$, $Y=R\,(M-T\,C)$ net contribution margin.
These equations are served verbatim by `GET /api/v1/methodology` (source: `src/utils/math_formulas.py`).

**CATE on net margin**
$$\tau_{\text{margin}}(x)=\mathbb{E}\left[Y_i(1)-Y_i(0)\mid X_i=x\right]$$

**Decomposed expected net lift** (cost paid by *all* redeemers)
$$\text{ENL}(x)=\underbrace{\tau_R(x)\,\hat M(x)}_{\text{incremental gross profit}}-\underbrace{\hat P(R{=}1\mid T{=}1,x)\,C(x)}_{\text{expected incentive cost}},\qquad \hat P(R{=}1\mid T{=}1,x)=\hat P(R{=}1\mid T{=}0,x)+\tau_R(x)$$

Because $M$ and $C$ are known per customer, the models estimate only the **renewal** CATE $\tau_R$ and the baseline $P_0$, and
$$\tau_{\text{margin}}(x)=\tau_R(x)\,(M-C)-P_0(x)\,C\;=\;\text{ENL}(x)$$
(unit-tested). The margin-LCB follows by propagating the $\tau_R$ spread: $\hat\tau_{\text{LCB}}=\hat\tau_{\text{margin}}-z_{1-\alpha}\,|M-C|\,\hat\sigma_{\tau_R}$.

**DragonNet targeted regularization** (outcome = renewal; $\ell_{\text{outcome}}$ = BCE, $\ell_{\text{treg}}$ = squared error on probabilities)
$$\mathcal{L}(\theta,\epsilon)=\frac1n\sum_{i=1}^{n}\Big[\ell_{\text{outcome}}\big(y_i,\hat Q(t_i,x_i;\theta)\big)+\alpha\,\ell_{\text{BCE}}\big(t_i,\hat g(x_i;\theta)\big)+\beta\,\ell_{\text{treg}}\Big(y_i,\hat Q(t_i,x_i;\theta)+\epsilon\Big(\tfrac{t_i}{\hat g(x_i)}-\tfrac{1-t_i}{1-\hat g(x_i)}\Big)\Big)\Big]$$

**Causal Forest DML orthogonalization**
$$\tilde Y=Y-\hat m(X),\quad \tilde T=T-\hat e(X),\qquad \hat\tau(x)=\arg\min_\tau \sum_i \alpha_i(x)\,\big(\tilde Y_i-\tau\,\tilde T_i\big)^2$$
with $\alpha_i(x)$ honest-forest weights; $\hat m,\hat e$ are cross-fitted XGBoost (CUDA) models; intervals from `effect_interval`.

**Doubly robust off-policy evaluation**
$$\hat V_{\text{DR}}(\pi)=\frac1n\sum_{i=1}^{n}\Big[\hat\mu_{\pi(x_i)}(x_i)+\frac{\mathbb{I}(T_i=\pi(x_i))}{\hat e(x_i)^{\pi(x_i)}(1-\hat e(x_i))^{1-\pi(x_i)}}\big(Y_i-\hat\mu_{T_i}(x_i)\big)\Big]$$
Evaluated on the RCT cohort where $e=0.5$ is known; $\hat\mu_t$ are XGBoost outcome models trained on the observational split only.

**Risk-adjusted activation rule**
$$\pi^*(x)=\mathbb{I}\Big(\hat\tau_{\text{margin}}(x)>0\;\land\;\hat\tau_{\text{LCB},1-\alpha}(x)>\tau_{\min}\;\land\;\big[\hat M(x)-C(x)\big]\ge\gamma_{\text{floor}}\,\hat G(x)\Big)$$

**Identification assumptions.** *Ignorability* $(Y(0),Y(1))\perp T\mid X$ (historical discount rule used observed features only; RCT satisfies it by design) ·
*Positivity* $0<e(x)<1$ (propensities clipped to [0.05, 0.95]) · *SUTVA* (no interference, one offer version).

---

## 6. Data design

* 50,000 customers; **observational 80%** treated by a historical rule (inactive, deal-prone, low-engagement customers get the 20% discount more often → confounded but ignorable) and a **randomized 20% RCT** cohort (p = 0.5).
* Raw behavioural logs → 10 engineered features: `price_elasticity_idx`, `discount_sensitivity_ratio`, `trailing_12m_gross_margin_pct`, `avg_basket_gross_revenue`, `return_rate`, `ipt_acceleration_ratio`, `days_since_last_order`, `campaign_open_velocity`, `unsubscribe_risk_score`, `loyalty_points_to_threshold_ratio` (+ categorical `favorite_category`, `loyalty_tier` for copywriting).
* Confounding is real: the naive treated-vs-control renewal gap in the observational cohort is **−24 points**, while the true average effect is **+7 points** (`outputs/feature_viz/covariate_balance.png`).
* Ground truth (`archetype`, `tau_*_true`) lives in a **separate file**, used only inside `benchmark()`; a test asserts it never reaches the training path.
* Splits: `obs_train` 34k (fit) · `obs_val` 6k (early stopping) · `rct_val` 3k (model selection) · `rct_test` 6.9k (all reported metrics).

---

## 7. Results (RCT test cohort, n = 6,934, 20% discount)

Model comparison (trained on RTX 3090; `outputs/metrics/model_comparison.json`):

| Model | Train time | Qini coef. (net margin $) | corr(τ̂_R, truth) | 95% CI coverage of τ_R | π\* DR-OPE lift ($/customer) |
|---|---|---|---|---|---|
| **DragonNet (CUDA, 5-member ensemble)** ⭐ | 65 s | 10,492 | 0.972 | 94% | 0.948 |
| TARNet (CUDA) | 54 s | 10,545 | 0.971 | 95% | 0.938 |
| X-Learner (XGB-CUDA) | 30 s | 10,499 | 0.909 | 82% | 0.712 |
| DR-Learner (XGB-CUDA) | 61 s | 10,298 | 0.825 | 82% | 0.604 |
| CausalForestDML (XGB-CUDA) | 12 s | 10,546 | 0.954 | 89% | 0.980 |

All Qini coefficients lie within each other's bootstrap CIs (≈ 9.0k–11.8k): **ranking quality is statistically indistinguishable across models**; they differ in effect-size calibration, which is what the guardrails use.
The CausalForestDML has the best test lift by a small margin but lost on the validation cohort, so it was not selected.

**Model selection rule.** The first version selected on validation Qini, which picked the X-Learner by a hair despite worse calibration.
I changed the rule, *after seeing that result*, to "highest DR-OPE net-margin lift of π\* on the RCT-validation cohort" because the deployed decision depends on magnitudes. This is a post-hoc change; the test cohort was not used for selection under either rule.

Policy comparison, best model (DragonNet), DR-OPE vs sending nothing:

| Policy | Treated | Net margin lift $/customer (95% CI) | Total on test cohort | ROI | Margin given to baseline renewers |
|---|---|---|---|---|---|
| Blanket 20% discount | 100% | **−7.31** (−8.16, −6.43) | −$50,662 | −0.57 | $76,635 |
| Churn-risk targeting | 55% | +0.26 (−0.46, +0.98) | +$1,796 | 0.06 | $20,956 |
| Naive uplift (τ̂_R > 0) | 53% | +0.22 (−0.52, +1.03) | +$1,508 | 0.04 | $25,013 |
| **Margin-aware π\*** | **16%** | **+0.95** (+0.30, +1.58) | **+$6,571** | **0.34** | **$10,711** |

Paired bootstrap of the *difference* π\* − alternative: vs blanket **+8.31** (7.67, 8.95); vs churn-risk **+0.74** (0.30, 1.20); vs naive uplift **+0.83** (0.30, 1.33), all CIs exclude 0.
The unpaired per-policy intervals above overlap with the churn-only and naive policies; the paired comparison is the right test. An oracle that knows the true τ_margin would earn +0.76 on the same customers, so the +0.95 estimate is within sampling noise of it (not a claim of beating the oracle).

Portfolio simulator (all 50k customers, model-estimated; `POST /api/v1/policy/simulate`, margin floor 15%, LCB 95%, ghost 5%):

| Discount | Blanket net margin | Churn-only | Naive uplift | **Margin-aware** (treated) | Cannibalized margin saved vs blanket |
|---|---|---|---|---|---|
| 10% | −$129,381 | +$62,749 | +$77,900 | **+$88,869** (22%) | $222,035 |
| 20% | −$387,245 | +$6,598 | +$8,953 | **+$45,578** (15%) | $487,891 |

**Not reproduced:** the brief mentions "+15–25% incremental net retention revenue". In this simulation the margin-aware policy adds about **+4% of baseline portfolio margin at 20% off and about +7% at 10% off**; I did not tune the data to hit a target. Shallower discounts are better here because margin is eroded less per redeemer.

Figures (300 DPI) in `outputs/plots/`: `qini_and_uplift_curves.png`, `decile_calibration.png`, `policy_comparison.png`, `model_benchmark.png`, `quadrant_segmentation.png`, `dragonnet_training_curve.png`.

### Streamlit app (full-height screenshots from `run_e2e.sh`, in `outputs/screenshots/`)

| Tab | Screenshot |
|---|---|
| 1 · Executive KPI & policy simulator | ![](outputs/screenshots/tab1_executive_kpi.png) |
| 2 · Uplift curves & model benchmarks | ![](outputs/screenshots/tab2_uplift_benchmarks.png) |
| 3 · Quadrants & guardrail explorer | ![](outputs/screenshots/tab3_quadrants.png) |
| 4 · Customer inspector & Qwen3-VL studio | ![](outputs/screenshots/tab4_inspector_qwen.png) |
| 5 · Methodology & API docs | ![](outputs/screenshots/tab5_methodology_api.png) |
| 6 · **End-to-end flow & metrics** | ![](outputs/screenshots/tab6_end_to_end_flow.png) |

### End-to-end flow (Tab 6)

Tab 6 walks the whole pipeline in six stages. Each stage has a flow diagram whose nodes carry live metrics, a metrics row/table,
and **at least two worked examples**. Three real customers from the RCT test cohort are tracked through every stage so the examples connect:
**A** Persuadable (offer sent), **B** Sure Thing (suppressed), **C** Sleeping Dog (suppressed); a fourth, **D**, is a borderline case at the guardrail stage.
All values come from `outputs/` artifacts at render time (ground truth appears only as a labelled synthetic check).

| Stage | Flow | Stage metrics (this run) | Worked examples |
|---|---|---|---|
| 1 Data & features | generator → RCT/observational assignment → raw logs → 10 features + M, G, C → splits | 50,000 customers; archetype mix 25/35/28/12; naive observed effect **−25.5%** vs true **+6.4%**; treated share 35.2%; RCT max standardized mean difference 0.023 | A and B: raw log fields → engineered features (basket $119 → margin 68.6%, elasticity 1.88, M = $81.71, C = $23.81, …) |
| 2 Training (GPU) | nuisance → DragonNet/TARNet → X/DR-Learner → CausalForestDML → select | DragonNet 65 s, corr with truth 0.972, 95% CI coverage 94%; others in the table in section 7 | A, C, B: five models' τ̂_R ± 1.96σ vs truth, e.g. A truth +0.293 vs DragonNet +0.315 ± 0.063 |
| 3 Evaluation (RCT) | score → Qini/AUUC → deciles → DR-OPE of 4 policies | Qini 10,492; π\* +$0.95/cust vs blanket −$7.31/cust | Decile 1: predicted +$7.55, observed +$5.60 (±5.54); decile 10: predicted −$27.55, observed −$28.17 (±2.35) |
| 4 Guardrails | quadrant → τ_margin > 0 → LCB → margin floor → ghost holdout → decision | funnel on 6,934: 1,573 → 1,180 → 1,180 → **1,120 offers (16.2%)**; 60 ghost-held out; all offers are Persuadables (61.6% of that quadrant) | A SEND (τ_margin $8.31, LCB $5.27); B SUPPRESS (−$18.89, Sure-Thing cannibalization); C SUPPRESS (−$12.27, Sleeping Dog); D SUPPRESS (+$1.73 but LCB −$0.74) |
| 5 Copy & compliance | approved Persuadable → LLM → regex audit → LLM reviewer → ship or template | regex audit 7/7 labelled probe strings correct; local LLM online | compliant 20%-off copy passes; "30% off … biggest discount ever" rejected (unauthorized depth 30%); live LLM button for A |
| 6 Serving & portfolio | `/score/single` → `/score/batch` → `/policy/simulate` → 50k-customer GPU simulation | π\* +7.4% of baseline portfolio margin at 10% off, +3.8% at 20% off | 10% off: π\* +$88,869 vs blanket −$129,381; 20% off: π\* +$45,578 vs blanket −$387,245 |

The "overall pipeline result" header on the tab summarizes the run: best model, π\* and blanket lift per customer, offer rate, ROI, cannibalized margin saved ($65,924, 86% less than blanket on the test cohort), plus the guardrail funnel chart.

---

## 8. API reference (curl examples with real outputs)

Swagger UI: `http://127.0.0.1:5055/apidocs`. Errors are JSON: `{"error": "...", "message": "..."}` with 400/404/500.

**GET /health**
```bash
curl -s http://127.0.0.1:5055/health
```
```json
{"status":"ok","gpu":{"name":"NVIDIA GeForce RTX 3090","cuda":true,"torch":"2.15.0+cu132","cuda_runtime":"13.2","bf16":true, "...":"..."},
 "model":{"best_model":"DragonNet","selected_on":"rct_val DR-OPE net-margin lift of the guardrailed policy pi*","features":["price_elasticity_idx","..."],"default_discount":0.2},
 "llm":{"online":true,"base_url":"http://127.0.0.1:1234/v1","model":"qwen3-vl-30b-a3b-instruct","model_served":true}}
```

**GET /api/v1/methodology** – LaTeX equations, assumptions, quadrant rules, active thresholds
```bash
curl -s http://127.0.0.1:5055/api/v1/methodology
# keys: formulas{cate_margin, expected_net_lift, dragonnet_loss, dml_orthogonalization, dr_ope, activation_rule, margin_composition},
#       assumptions, quadrants, active_guardrails{lcb_alpha:0.05, tau_min:0.0, margin_floor:0.15, ghost_holdout_pct:0.05, ...}
```

**POST /api/v1/score/single**
```bash
curl -s -X POST http://127.0.0.1:5055/api/v1/score/single -H "Content-Type: application/json" -d '{
 "customer":{"customer_id":"C-1001","price_elasticity_idx":2.1,"discount_sensitivity_ratio":0.64,"trailing_12m_gross_margin_pct":0.58,
  "avg_basket_gross_revenue":122,"return_rate":0.08,"ipt_acceleration_ratio":0.95,"days_since_last_order":40,"campaign_open_velocity":1.4,
  "unsubscribe_risk_score":0.0,"loyalty_points_to_threshold_ratio":0.39,"favorite_category":"Beauty","loyalty_tier":"Gold"},
 "discount":0.2,"ghost_holdout_pct":0,"generate_copy":true}'
```
```json
{"customer_id":"C-1001","model":"DragonNet","discount":0.2,
 "tau_margin":4.74,"tau_margin_ci95":[1.73,7.76],"tau_margin_lcb":2.21,"tau_renewal":0.312,"baseline_renewal_prob":0.398,"expected_net_lift":4.74,
 "quadrant":"Persuadable",
 "guardrails":{"positive_cate":true,"lcb_above_threshold":true,"margin_floor_ok":true,"post_discount_margin_pct":0.38,"is_ghost_holdout":false},
 "reasons":["APPROVED"],"action":"SEND_OFFER",
 "copy":{"copy":"Enjoy 20% off your next beauty purchase—your favorite category just got better. Welcome back!","source":"llm",
         "approved_offer":"20% off","audit":{"passed":true,"method":"regex+llm","found_percentages":[20.0]}}}
```
Optional body fields: `offer_type` (`discount`|`points`), `points_value`, `lcb_alpha`, `margin_floor`, `ghost_holdout_pct`. Copy is only generated for approved Persuadables.

**POST /api/v1/score/batch** (the four personas)
```bash
curl -s -X POST http://127.0.0.1:5055/api/v1/score/batch -H "Content-Type: application/json" -d '{"customers":[ ... ],"discount":0.2,"ghost_holdout_pct":0}'
```
```json
{"summary":{"n_customers":4,"offers_sent":1,"suppressed":3,"total_incremental_net_margin":4.68,"cannibalization_saved":30.98,
  "expected_incentive_spend":17.28,"roi":0.27,"quadrant_counts":{"Persuadable":1,"Sure Thing":1,"Lost Cause":1,"Sleeping Dog":1},
  "suppression_breakdown":{"NEGATIVE_NET_LIFT":3,"LCB_BELOW_THRESHOLD":3,"MARGIN_FLOOR_BREACH":2,"SURE_THING_CANNIBALIZATION":1,"LOST_CAUSE_NO_RESPONSE":1,"SLEEPING_DOG_HARM":1},"ghost_holdout_count":0},
 "decisions":[{"customer_id":"Persuadable","action":"SEND_OFFER",...},{"customer_id":"Sure_Thing","action":"SUPPRESS",...},...]}
```

**POST /api/v1/policy/simulate**
```bash
curl -s -X POST http://127.0.0.1:5055/api/v1/policy/simulate -H "Content-Type: application/json" \
     -d '{"discount":0.10,"lcb_alpha":0.05,"margin_floor":0.15,"ghost_holdout_pct":0.05}'
# policies.{blanket,churn_only,naive_uplift,margin_aware}.{treat_rate,incremental_net_margin,roi,cannibalized_margin,...},
# cannibalization_saved_vs_blanket, net_margin_gain_vs_blanket, roi_lift_vs_blanket, guardrails, note
```

**POST /api/v1/llm/audit-banner** – `{"image_base64":"...","offer_type":"discount","value":0.2}`; returns `{"passed": null, "note": "..."}` when the LLM is offline.

**Validation example**
```bash
curl -s -X POST http://127.0.0.1:5055/api/v1/score/single -H "Content-Type: application/json" -d '{"customer":{"return_rate":5}}'
# {"error":"validation_error","message":"missing feature 'price_elasticity_idx'"}
```

---

## 9. Implementation notes

* **GPU use.** DragonNet/TARNet: PyTorch CUDA, bf16 autocast (loss math in fp32), AdamW + cosine annealing, 5-member bootstrap ensemble × 10 MC-dropout passes. X/DR-Learner and CausalForestDML nuisances: `XGBoost(tree_method="hist", device="cuda")`. Policy simulator and DR-OPE / Qini bootstrap CIs: torch GPU tensors (CuPy is optional and not required).
* **Uncertainty.** CausalForestDML: asymptotic CIs from `effect_interval`. DragonNet: ensemble + MC-dropout predictive spread (heuristic, empirical coverage 94% on τ_R here). X/DR-Learner: bootstrap refits (8); empirical coverage only 82%, so their LCBs are optimistic.
* **Dose-response assumption.** Models are trained at the historical 20% discount. For other depths the simulator/API scale the effect as $\tau_R(d)=\tau_R(d_0)\,(d/d_0)^{\kappa}$ with $\kappa=0.5$ (config). This is an *assumption*, not something learned; validate with a multi-depth experiment before trusting off-20% numbers.
* **XGBoost + threads on Windows.** XGBoost-CUDA inference from worker threads (Flask/Streamlit) crashed the process at teardown. Training stays on the GPU in the main thread; serving converts every XGBoost estimator to CPU (`force_xgb_cpu`), which is cheap for 10 features.
* **Ghost holdout.** `SHA-256(salt:customer_id)` → uniform [0,1); < 5% ⇒ suppressed, only counted when otherwise eligible, appended to `outputs/logs/holdout_audit.jsonl`.
* **LLM safety.** Generated copy must contain only the approved offer (regex check of every % / points figure, plus an LLM reviewer). Non-compliant LLM output is replaced by a template. Banner audits use Qwen3-VL vision input.

## 10. Tests

`pytest tests/test_math_and_models.py` (20 tests, ~18 s; also pass with `CUDA_VISIBLE_DEVICES=""`):
archetype mix and τ ranges, confounding vs RCT, no-leakage, ENL ≡ margin-CATE, Qini/DR-OPE on a known effect, DragonNet CUDA forward/backward and CATE recovery,
trained-model recovery and policy ordering, guardrail truth table, margin-floor monotonicity, ghost-holdout determinism/rate/audit log, LLM compliance regex and offline fallback,
and API contracts (health, methodology, single, batch, simulate, validation errors, Swagger spec).
`tests/verify_e2e_playwright.py` checks all 6 tabs render with no Streamlit exception and saves full-page screenshots.

## Presentation

`presentation/Margin_Aware_Retention_Offers_End_to_End.pptx` (49 slides) walks through the whole flow: table of contents, executive summary, documentation map, overall / flow-level / stage-level metrics, all five models compared at every stage, six scenario stories told with the Streamlit screenshots, an appendix (data design, equations, configuration, full metrics, API, tests, repo), a four-slide glossary and an abbreviations slide. It is generated from `outputs/metrics/` and the screenshots by `presentation/build_deck.js`:

```bash
cd presentation && npm install && npm run build
```

## Limitations and honest caveats

* Synthetic data; real data will have weaker signal, unobserved confounding and non-stationarity. The RCT cohort is what makes the evaluation credible, so keep a ghost holdout in production.
* Single binary offer at one historical depth; no multi-arm or survival trigger (out of scope for v1).
* Reported policy values are DR estimates with sampling noise (n ≈ 6.9k); differences between models are mostly inside noise, differences between policies and blanket discounting are not.
* The renewal outcome is one cycle; there is no lifetime-value horizon in $M$.
