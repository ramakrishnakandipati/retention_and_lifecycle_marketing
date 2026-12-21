# Margin-Aware Retention Offers via Causal Uplift Modeling (CATE)

GPU-accelerated causal-ML system that decides **who should receive a retention discount** by estimating the
**Conditional Average Treatment Effect on net contribution margin**, then enforcing economic guardrails
(lower confidence bound, margin floor, ghost holdout). Includes a Flask REST API with Swagger, a 6-tab Streamlit app (including an end-to-end flow tab),
and an optional local **Qwen3-VL-30B-A3B-Instruct** copywriter / compliance auditor with offline fallbacks.

> **Everything here runs on synthetic data** with known ground-truth effects, so model recovery can be verified.
> Numbers below are properties of that simulation, not forecasts for a real business. See [Limitations](#limitations-and-honest-caveats).

**Contents:** [1 Business problem](#1-business-problem-and-economic-intuition) · [2 Architecture and stage flows](#2-architecture) · [3 Layout](#3-repository-layout) · [4 Setup](#4-setup) · [5 Math](#5-mathematical-appendix) · [6 Data](#6-data-design) · [7 Results, metrics and model comparison](#7-results-rct-test-cohort-n--6934-20-discount) · [8 API](#8-api-reference-curl-examples-with-real-outputs) · [9 Notes](#9-implementation-notes) · [10 Tests](#10-tests) · [Presentation](#presentation) · [Limitations](#limitations-and-honest-caveats)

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

This section is organised from the outside in: the whole system (2.1), who owns what (2.2), how the code is layered (2.3), what happens at request time (2.4), which files connect the stages (2.5), the decision rule (2.6) and finally the six pipeline stages one at a time (2.7).

### 2.1 System overview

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

**How to read it, step by step**

1. **Generate.** `synthetic_generator` creates 50,000 customers from four hidden archetypes. Treatment is assigned in two ways: 80% by a confounded historical rule (so the observational data is biased, like real CRM history) and 20% by a fair coin (the RCT cohort). Hidden truth (`archetype`, `p0_true`, `tau_*_true`) goes to a separate file.
2. **Engineer features.** Raw behaviour logs (orders, revenue, COGS, emails, loyalty points) become 10 model features plus three economic quantities per customer: margin per renewal `M`, basket revenue `G`, and incentive cost `C = d·G`.
3. **Train on observational data only.** Five effect models and the nuisance models (baseline renewal `P0`, outcome models `μ0/μ1`) are fitted on `obs_train`. They never see the RCT rows, which keeps the evaluation honest.
4. **Evaluate on the RCT.** Because treatment was randomised there, simple differences in means are unbiased. Qini/AUUC, decile calibration and doubly-robust off-policy evaluation (DR-OPE) are computed per model; ground truth is consulted only to report recovery (correlation, RMSE, interval coverage).
5. **Select.** The model with the highest DR-OPE net-margin lift of the guardrailed policy π\* on the *validation* RCT cohort is saved as the serving model. The test cohort is not used for selection.
6. **Serve.** `ScoringService` loads the model once and is shared by the Flask API and the Streamlit app. Both call the same `guardrails.py`, so a decision is identical on every surface.
7. **Explain and write.** Every decision carries reason codes. For approved Persuadables the copywriter asks the local Qwen3-VL for text, audits it against the approved offer, and falls back to a template if the LLM is offline or non-compliant.

### 2.2 Component responsibilities

| Component | Module | Responsibility | Reads | Writes | Runs on |
|---|---|---|---|---|---|
| Config | `src/utils/config.py`, `configs/config.yaml` | Single source of every threshold and hyper-parameter | YAML, `.env` | in-memory config | CPU |
| GPU utilities | `src/utils/gpu_utils.py` | CUDA detection, seeding, bf16 check, `force_xgb_cpu()` for serving | - | - | CPU / GPU |
| Equation registry | `src/utils/math_formulas.py` | LaTeX + assumptions used by API, UI and README | - | - | CPU |
| Data generator | `src/data/synthetic_generator.py` | Archetypes, confounded + RCT assignment, outcomes | config | `raw_customers.parquet`, `ground_truth.parquet` | CPU |
| Feature engineering | `src/data/feature_engineering.py` | 10 features, M/G/C, splits, balance plots | raw logs | `customers.parquet`, `feature_viz/*.png` | CPU |
| DragonNet / TARNet | `src/models/dragonnet_cuda.py` | Neural CATE with ensemble + MC-dropout uncertainty | obs_train/val | `*.pt` | **CUDA, bf16** |
| Meta-learners | `src/models/meta_learners_gpu.py` | X-, DR-Learner, CausalForestDML | obs_train | `*.joblib` | **XGBoost CUDA** |
| Trainer | `src/models/trainer.py` | Fit all, benchmark, select, write registry | features | `model_comparison.json`, `registry.json` | GPU |
| Evaluation | `src/evaluation/uplift_metrics.py`, `visualizer.py` | Qini, AUUC, deciles, IPS, DR-OPE, bootstrap CIs, 300-DPI plots | predictions, RCT | `outputs/metrics`, `outputs/plots` | GPU tensors |
| Guardrails | `src/policy/guardrails.py` | Quadrant, ENL, LCB, margin floor, ghost holdout, reason codes | model output | `holdout_audit.jsonl` | CPU |
| Copywriter | `src/policy/llm_copywriter.py` | Prompt, regex + LLM audit, banner audit, template fallback | decision | copy + audit | local LLM |
| Scoring service | `src/policy/service.py` | Load artifacts, score, simulate portfolio | `outputs/models` | decisions, KPIs | CPU (XGB), GPU (torch) |
| API | `src/api/app.py` | REST + Swagger, validation, JSON errors | service | JSON | CPU |
| UI | `src/ui/streamlit_app.py`, `flow_tab.py` | 6 tabs incl. end-to-end flow | service, `outputs/` | screens | CPU |

### 2.3 Layered view

```mermaid
flowchart TB
  subgraph L1[Presentation layer]
    UI[Streamlit app<br/>6 tabs]
    API[Flask API<br/>Swagger at /apidocs]
  end
  subgraph L2[Application layer]
    SVC[ScoringService<br/>score_single, score_batch, simulate_portfolio]
    COPY[llm_copywriter<br/>generate, audit, fallback]
  end
  subgraph L3[Domain layer]
    GR[guardrails<br/>quadrant, LCB, margin floor, ghost holdout]
    MATH[math_formulas<br/>ENL, tau_margin composition]
  end
  subgraph L4[Model layer]
    MODELS[DragonNet, TARNet, X, DR, CausalForestDML<br/>common interface: fit X y t, predict X -> tau, interval, std]
    NUIS[Nuisance models<br/>P0, mu0, mu1]
  end
  subgraph L5[Data and artifacts]
    ART[(outputs/models, metrics, plots, logs)]
  end
  UI --> SVC
  API --> SVC
  SVC --> GR
  SVC --> COPY
  GR --> MATH
  SVC --> MODELS
  SVC --> NUIS
  MODELS --> ART
  NUIS --> ART
```

Design rules that fall out of the layering: the UI and the API contain **no** business logic; every model implements the same small interface so they are interchangeable in the guardrail layer; and every equation is written once (`math_formulas.py`) and reused by the API, the UI and this README.

### 2.4 Request-time sequence (`POST /api/v1/score/single`)

```mermaid
sequenceDiagram
  autonumber
  participant Client
  participant API as Flask API
  participant SVC as ScoringService
  participant MDL as Best model + nuisance
  participant GR as guardrails
  participant LLM as Qwen3-VL (optional)
  Client->>API: customer features, discount, options
  API->>API: validate 10 features, ranges, option types
  API->>SVC: score_single(customer, d)
  SVC->>MDL: predict tau_R and std, then P0
  MDL-->>SVC: tau_R, sigma, P0
  SVC->>GR: compose tau_margin = tau_R(M-C) - P0*C, LCB
  GR->>GR: quadrant, tau_margin > 0, LCB, margin floor, SHA-256 ghost bucket
  GR-->>SVC: action, reasons, guardrail flags
  alt SEND_OFFER and Persuadable and generate_copy
    SVC->>LLM: prompt with the exact approved offer
    LLM-->>SVC: draft copy (or offline)
    SVC->>SVC: regex audit of every percent or points figure
    SVC->>SVC: template fallback if non-compliant or offline
  end
  SVC-->>API: decision + CI + copy + audit
  API-->>Client: JSON
```

### 2.5 Artifact lineage

| Artifact | Produced by (stage) | Consumed by | Notes |
|---|---|---|---|
| `outputs/data/raw_customers.parquet` | 1 generator | 1 features | raw behaviour logs, treatment, outcome, RCT flag |
| `outputs/data/ground_truth.parquet` | 1 generator | 2/3 benchmark only | never loaded by training code (tested) |
| `outputs/data/customers.parquet` | 1 features | 2 trainer, service | 10 features + M, G, C + split labels |
| `outputs/feature_viz/*.png` | 1 features | README, UI | covariate balance, distributions |
| `outputs/models/*.pt, *.joblib`, `registry.json` | 2 trainer | 3 evaluation, 4-6 service | best model name recorded in registry |
| `outputs/data/rct_test_predictions.parquet`, `scores_best.parquet` | 2 trainer | 3 evaluation, UI tabs 2, 3, 6 | per-customer τ̂, σ for every model; best-model scores |
| `outputs/metrics/model_comparison.json` | 3 evaluation | UI tab 2/6, README, deck | every metric in section 7.2 |
| `outputs/metrics/decile_calibration.csv` | 3 evaluation | UI, README, deck | predicted vs observed per decile |
| `outputs/plots/*.png` | 3 evaluation | README | 300 DPI |
| `outputs/logs/holdout_audit.jsonl` | 4 guardrails | compliance review | one line per ghost-held-out customer |
| `outputs/screenshots/*.png` | Playwright | README, deck | full-height captures of all 6 tabs |

### 2.6 Decision guardrail flow

```mermaid
flowchart TD
  X[Customer features x, offer depth d] --> M[tau_R, P0, tau_std from model]
  M --> Q["Compose tau_margin = tau_R*(M-C) - P0*C<br/>LCB = tau_margin - z*abs(M-C)*std"]
  Q --> A{tau_margin > 0?}
  A -- no --> S1[SUPPRESS: NEGATIVE_NET_LIFT]
  A -- yes --> B{LCB > tau_min?}
  B -- no --> S2[SUPPRESS: LCB_BELOW_THRESHOLD]
  B -- yes --> C{"(M-C) >= floor * G ?"}
  C -- no --> S3[SUPPRESS: MARGIN_FLOOR_BREACH]
  C -- yes --> H{SHA-256 ghost bucket < 5%?}
  H -- yes --> S4[SUPPRESS: GHOST_HOLDOUT<br/>logged to holdout_audit.jsonl]
  H -- no --> OK[SEND_OFFER]
  OK --> L{Persuadable?}
  L -- yes --> CP[LLM copy for the exact approved offer<br/>regex + LLM compliance audit]
```

Quadrant labels (Persuadable / Sure Thing / Lost Cause / Sleeping Dog) are assigned from τ_R and P0 using thresholds in `configs/config.yaml`
and are attached to every decision as explanation; the **send/suppress decision is the economic rule π\***.

| Guardrail | Question it answers | Default | Failure it prevents | Reason code |
|---|---|---|---|---|
| Positive CATE | Does the offer make money on average for people like this? | τ_margin > 0 | Paying for no gain | `NEGATIVE_NET_LIFT` |
| Lower confidence bound | Are we *reliably* positive, not just on average? | LCB (α = 0.05) > τ_min = $0 | Acting on noisy estimates | `LCB_BELOW_THRESHOLD` |
| Margin floor | Is enough margin left after the discount? | (M − C) ≥ 15% of basket | Thin-margin renewals | `MARGIN_FLOOR_BREACH` |
| Ghost holdout | Can we keep measuring the true effect in production? | 5% by SHA-256 hash | Losing the control group | `GHOST_HOLDOUT` |
| Quadrant explanation | Which kind of customer is this? | τ_R ≥ 0.08, τ_R ≤ −0.03, P0 ≥ 0.65 | Unexplained decisions | `SURE_THING_CANNIBALIZATION`, `LOST_CAUSE_NO_RESPONSE`, `SLEEPING_DOG_HARM` |
| Approved | All checks passed | - | - | `APPROVED` |

### 2.7 Stage-by-stage flows

The pipeline has six stages. For each one: a flow diagram, the steps, the stage metrics (with this run's values), worked examples and the code that implements it. Three real customers from the RCT test cohort are tracked through all stages: **A** `C034199` (Persuadable), **B** `C002369` (Sure Thing), **C** `C015777` (Sleeping Dog), and **D** `C018055` (borderline case at stage 4). The same flows, with live numbers, are in **Tab 6** of the Streamlit app.

```mermaid
flowchart LR
  S1["1 Data and features"] --> S2["2 Train causal models"] --> S3["3 Evaluate on RCT"] --> S4["4 Guardrails"] --> S5["5 Copy and compliance"] --> S6["6 Serve and simulate"]
```

#### Stage 1 · Data and features

```mermaid
flowchart LR
  G["Generator<br/>50,000 customers<br/>4 archetypes 25/35/28/12"] --> AS["Assignment<br/>20% RCT p = 0.5<br/>80% historical rule"]
  AS --> RAW["Raw behaviour logs<br/>orders, revenue, COGS,<br/>emails, loyalty points"]
  RAW --> FE["Feature engineering<br/>10 features + M, G, C"]
  FE --> SP["Splits<br/>obs_train 34,081<br/>obs_val 6,014<br/>rct_val 2,971<br/>rct_test 6,934"]
  G -.-> GT[("ground_truth.parquet<br/>never used for fitting")]
```

**Steps**
1. Draw each customer's archetype and hidden traits; derive baseline renewal `P0` and true effect `τ_R` from the archetype ranges.
2. Assign treatment. The 20% RCT cohort gets a coin flip; the 80% observational cohort is treated by a rule that favours inactive, deal-prone, low-engagement customers (propensity clipped to 0.07–0.93). This makes the observational data **confounded but ignorable**.
3. Simulate raw logs and the renewal outcome `R ~ Bernoulli(P0 + T·τ_R)`; compute net margin `Y = R·(M − T·C)`.
4. Engineer 10 features (price elasticity, discount sensitivity, 12-month gross margin, basket revenue, return rate, purchase-interval acceleration, recency, email open velocity, unsubscribe risk, loyalty progress) and the per-customer economics M, G, C.
5. Split: `obs_train` fits models, `obs_val` early-stops neural nets, `rct_val` selects the model, `rct_test` reports everything.

| Stage 1 metric | What it checks | This run |
|---|---|---|
| Naive observed effect | How wrong a plain treated-vs-control comparison is | **−25.5%** vs true **+6.4%** (wrong sign) |
| Treated share (observational) | Strength of the historical rule | 35.2% |
| RCT max \|SMD\| | Covariate balance of the randomised cohort | 0.023 (balanced; < 0.1 is the usual bar) |
| Archetype mix | Generator matches the specification | 25 / 35 / 28 / 12 % |
| Split sizes | No overlap between fit, select, report | 34,081 / 6,014 / 2,971 / 6,934 |

**Examples.** *A* (Persuadable): basket $119.1, gross margin 68.6%, elasticity 1.88 → M = $81.71, C = $23.81. *B* (Sure Thing): basket $97.5, margin 36.5%, elasticity 1.22 → M = $35.60, C = $19.50: an offer would cost more than half of what a renewal earns.
**Code:** `src/data/synthetic_generator.py`, `src/data/feature_engineering.py`. **Tests:** archetype mix, τ ranges, confounding vs RCT, no ground-truth leakage.

#### Stage 2 · Train the causal models (GPU)

```mermaid
flowchart LR
  F["customers.parquet<br/>obs_train + obs_val"] --> NU["Nuisance models<br/>P0 from controls<br/>mu0, mu1 outcome models<br/>XGBoost CUDA"]
  F --> DN["DragonNet<br/>trunk + propensity head<br/>Q0/Q1 heads + epsilon"]
  F --> TN["TARNet<br/>trunk + Q0/Q1 heads"]
  F --> XL["X-Learner<br/>XGBoost CUDA"]
  F --> DR["DR-Learner<br/>XGBoost CUDA"]
  F --> CF["CausalForestDML<br/>EconML + XGB CUDA nuisances"]
  DN --> UQ["Uncertainty<br/>5 members x 10 MC-dropout passes"]
  TN --> UQ
  XL --> BS["Uncertainty<br/>8 bootstrap refits"]
  DR --> BS
  CF --> EI["Uncertainty<br/>effect_interval"]
  UQ --> REG[("registry.json<br/>*.pt, *.joblib")]
  BS --> REG
  EI --> REG
  NU --> REG
```

**Steps**
1. Fit nuisance models: `P0(x)` on control customers, and `μ0, μ1` for net-margin outcomes (used later by DR-OPE).
2. Fit each effect model for the **renewal** CATE `τ_R(x)`; margin is composed algebraically afterwards, so models only learn what is unknown.
3. Quantify uncertainty per customer: ensemble spread + MC-dropout (neural), bootstrap refits (meta-learners), asymptotic intervals (forest).
4. Score the RCT validation cohort and compute the guardrailed policy's DR-OPE lift; save the best model and a registry with training time, device and metrics.

| Model | Family | Hardware | Uncertainty | Train time |
|---|---|---|---|---|
| DragonNet | Neural, propensity head, targeted regularisation | PyTorch CUDA, bf16 | 5-ensemble × 10 MC-dropout | 65 s |
| TARNet | Neural, two outcome heads | PyTorch CUDA, bf16 | same | 54 s |
| X-Learner | Meta-learner (impute, blend by propensity) | XGBoost CUDA | 8 bootstrap refits | 30 s |
| DR-Learner | Meta-learner (doubly robust pseudo-outcome) | XGBoost CUDA | 8 bootstrap refits | 61 s |
| CausalForestDML | Honest forest on residualised Y and T | EconML + XGBoost CUDA | `effect_interval` | 12 s |

| Stage 2 metric (all models in 7.3) | Definition | Best model this run |
|---|---|---|
| corr(τ̂_R, truth) | How closely the estimated effect tracks the synthetic truth | DragonNet 0.972 |
| RMSE of τ_R | Typical size of the error in effect units | DragonNet / TARNet 0.034 |
| 95% CI coverage | Share of customers whose true τ_R lies in the model's interval | TARNet 95% (DragonNet 94%) |
| Training time | Wall clock on an RTX 3090 | CausalForestDML 12 s |

**Examples** (τ̂_R ± 1.96σ vs truth): *A* truth +0.293 → DragonNet +0.315 ± 0.063, forest +0.313 ± 0.036, DR-Learner +0.367 ± 0.209. *C* truth −0.120 → DragonNet −0.100 ± 0.139. *B* truth +0.013 → DragonNet −0.011 ± 0.052. All five agree on sign and rank; they differ in width.
**Code:** `src/models/`. **Tests:** DragonNet CUDA forward/backward, CATE recovery on a known effect, trained-model recovery.

#### Stage 3 · Evaluate on the randomised cohort

```mermaid
flowchart LR
  P["Score rct_test<br/>n = 6,934<br/>tau_margin per model"] --> Q["Rank customers<br/>Qini curve, AUUC"]
  P --> DC["Decile calibration<br/>predicted vs observed"]
  P --> PO["4 policies<br/>blanket, churn-risk,<br/>naive uplift, pi*"]
  PO --> OPE["DR-OPE value<br/>GPU bootstrap CI<br/>paired differences"]
  Q --> OUT[("model_comparison.json<br/>plots, decile CSV")]
  DC --> OUT
  OPE --> OUT
```

**Steps**
1. Compose `τ_margin = τ_R·(M−C) − P0·C` for every test customer and model.
2. Sort by predicted margin effect; the Qini curve accumulates the *observed* treated-minus-control margin as more of the top-ranked customers are treated. Qini coefficient = area between that curve and the random line.
3. Calibrate by deciles: compare mean predicted `τ_margin` with the observed treated-minus-control margin in each decile (valid because the cohort is randomised).
4. Evaluate four policies with DR-OPE and a GPU bootstrap (CIs), including the **paired** bootstrap of π\* minus each alternative.

| Stage 3 metric | Definition | DragonNet, this run |
|---|---|---|
| Qini coefficient | Area between the uplift gain curve and random targeting, in net-margin $ | 10,492 (95% CI 9,274–11,694) |
| AUUC | Area under the cumulative uplift curve | −4,659 (negative because blanket treating loses money) |
| Decile calibration | Predicted vs observed lift in each decile | decile 1: +$7.55 vs +$5.60 (±5.54); decile 10: −$27.55 vs −$28.17 (±2.35) |
| DR-OPE lift of π\* | Per-customer net margin vs sending nothing | **+$0.95** (95% CI +0.30, +1.58) |
| DR-OPE lift of blanket | Same, treating everyone at 20% | **−$7.31** (−8.16, −6.43) |

**Examples.** Decile 1 shows the model's best customers really do pay back; decile 10 shows the discount destroys margin where the model says it will.
**Code:** `src/evaluation/uplift_metrics.py`, `visualizer.py`. **Tests:** Qini and DR-OPE on a known effect.

#### Stage 4 · Guardrails turn estimates into decisions

```mermaid
flowchart LR
  A["6,934 scored"] --> B["tau_margin > 0<br/>1,573 pass"] --> C["LCB above tau_min<br/>1,180 pass"] --> D["margin floor ok<br/>1,180 pass"] --> E["ghost holdout<br/>60 held out"] --> F["SEND_OFFER<br/>1,120 offers = 16.2%"]
  B -.-> X1["suppress<br/>5,361"]
  C -.-> X2["suppress<br/>393"]
```

**Steps.** Apply the rules of section 2.6 in order; record the first failing rule plus all quadrant reason codes; hash `customer_id` with a salt and withhold 5% of otherwise eligible customers; append them to `holdout_audit.jsonl`.

| Quadrant (test cohort) | Customers | Offered | Mean τ_margin | Share of quadrant offered |
|---|---|---|---|---|
| Persuadable | 1,817 | 1,120 | +$3.71 | 61.6% |
| Sure Thing | 2,113 | 0 | −$19.33 | 0% |
| Lost Cause | 1,980 | 0 | −$1.58 | 0% |
| Sleeping Dog | 1,024 | 0 | −$14.09 | 0% |

**Examples.**

| Customer | P0 | τ_R | τ_margin | LCB | Decision | Why |
|---|---|---|---|---|---|---|
| A · Persuadable | 0.42 | +0.315 | +$8.31 | +$5.27 | **SEND_OFFER** | all checks pass; 49% of basket remains |
| B · Sure Thing | 0.96 | −0.011 | −$18.89 | −$19.59 | SUPPRESS | `SURE_THING_CANNIBALIZATION`, `NEGATIVE_NET_LIFT` |
| C · Sleeping Dog | 0.43 | −0.100 | −$12.27 | −$14.31 | SUPPRESS | `SLEEPING_DOG_HARM`, `MARGIN_FLOOR_BREACH` |
| D · Borderline | 0.43 | +0.271 | +$1.73 | −$0.74 | SUPPRESS | positive on average but `LCB_BELOW_THRESHOLD` |

**Code:** `src/policy/guardrails.py`. **Tests:** truth table, margin-floor monotonicity, holdout determinism, rate and audit log.

#### Stage 5 · Offer copy and compliance

```mermaid
flowchart LR
  AP["Approved Persuadable<br/>1,120 eligible"] --> LLM["Qwen3-VL copywriter<br/>prompt names the exact offer"]
  LLM --> RX["Regex audit<br/>every percent or points figure<br/>must equal the approved offer"]
  RX --> RV["LLM reviewer<br/>no extra benefits"]
  RV --> OK{"compliant?"}
  OK -- yes --> SHIP["Ship LLM copy"]
  OK -- no --> TPL["Template copy"]
  LLM -. offline .-> TPL
```

**Steps.** Build a prompt with the customer's tier, favourite category and the approved offer; generate; run the deterministic regex audit (always on); run the LLM reviewer (when online); on any failure, or if the server is down, use a template. Banner images can be audited with the vision input (`/api/v1/llm/audit-banner`).

| Stage 5 metric | This run |
|---|---|
| Regex audit accuracy on a labelled probe set | 7 of 7 correct |
| Candidates for copy | 1,120 Persuadables with SEND_OFFER |
| Behaviour when LLM is offline | template fallback, no failure |

**Examples.** *Approved:* "Hi! As a Gold member, enjoy 20% off when you renew …" → audit passed. *Rejected:* "Enjoy 30% off all Electronics … our biggest discount ever!" → audit failed (unauthorised depth 30%), template used.
**Code:** `src/policy/llm_copywriter.py`. **Tests:** compliance regex blocks hallucinated offers; offline fallback.

#### Stage 6 · Serving and portfolio simulation

```mermaid
flowchart LR
  REQ["POST /score/single<br/>one customer"] --> SV["ScoringService"]
  REQ2["POST /score/batch<br/>many customers"] --> SV
  REQ3["POST /policy/simulate<br/>depth, LCB, floor, ghost"] --> SIM["GPU tensor simulation<br/>50,000 customers<br/>4 policies"]
  SV --> OUT1["decision + CI + copy"]
  SV --> OUT2["batch KPIs<br/>net margin, cannibalization saved, ROI"]
  SIM --> OUT3["policy table<br/>vs blanket and churn-only"]
```

**Steps.** Validate input; score; apply guardrails; optionally generate copy. For the portfolio simulator, scale τ_R to the requested depth with the dose-response assumption `τ_R(d) = τ_R(d0)·(d/d0)^0.5`, apply all four policies to every customer on GPU tensors, and report net margin, ROI, treat rate and cannibalised margin.

| Discount | Policy | Net margin | Treated | ROI |
|---|---|---|---|---|
| 10% | Blanket | −$129,381 | 100% | - |
| 10% | **Margin-aware** | **+$88,869** (+7.4% of baseline margin) | 22% | 1.02 |
| 20% | Blanket | −$387,245 | 100% | - |
| 20% | **Margin-aware** | **+$45,578** (+3.8%) | 15% | 0.35 |

**Examples.** Cutting the depth from 20% to 10% nearly doubles π\*'s net margin because each redeemer erodes less margin; blanket still loses at both depths. Off-20% results are an assumption, not learned (see section 9).
**Code:** `src/api/app.py`, `src/policy/service.py`, `src/ui/`. **Tests:** API contracts for all endpoints.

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

Everything below comes from `outputs/metrics/model_comparison.json` and `decile_calibration.csv` (RTX 3090). Reading order: the headline (7.1), what each metric means (7.2), the five models compared in detail (7.3), policies (7.4), the portfolio view (7.5), metrics stage by stage (7.6) and the app screenshots (7.7).

### 7.1 Headline, flow-level metrics

| Metric | Margin-aware π\* | Blanket 20% | Meaning |
|---|---|---|---|
| Net-margin lift per customer (DR-OPE) | **+$0.95** (95% CI +0.30, +1.58) | −$7.31 (−8.16, −6.43) | Value vs sending nothing |
| Total on the test cohort | **+$6,571** | −$50,662 | Sum over 6,934 customers |
| Customers offered | 16.2% | 100% | Reach |
| Campaign ROI | 0.34 | −0.57 | Incremental net margin ÷ expected incentive spend |
| Margin given to baseline renewers (cannibalised) | $10,711 | $76,635 | Discount paid to people who would have renewed anyway |
| Cannibalised margin saved | **$65,924 (86%)** | - | Blanket minus π\* |
| Oracle on the same customers | +$0.76 | - | Ceiling if true effects were known for the customers chosen |

### 7.2 Metrics reference

Metrics are grouped by the question they answer. "Level" says where in the flow they apply; ↑ means higher is better, ↓ lower is better.

| Metric | Level | Definition | How it is computed here | Better |
|---|---|---|---|---|
| Net-margin lift ($/customer) | Flow | Average gain in net contribution margin of a policy vs sending nothing | DR-OPE on the RCT test cohort, GPU bootstrap CI | ↑ |
| Total lift ($) | Flow | Per-customer lift × customers | same | ↑ |
| Treat rate | Flow | Share of customers the policy offers | mean of π(x) | context |
| ROI | Flow | Incremental net margin per $ of expected incentive spend | lift total ÷ expected incentive spend | ↑ |
| Cannibalised margin | Flow | Discount paid to customers who would renew without it | Σ π(x)·P0(x)·C(x) | ↓ |
| Oracle lift | Flow | Lift of the same treated set using *true* τ (synthetic only) | uses `ground_truth.parquet` | ceiling |
| Paired lift difference | Flow | π\* minus an alternative, per customer, with CI | paired bootstrap | ↑ (CI excludes 0) |
| Naive observed effect | 1 | Treated-minus-control renewal rate in observational data | simple difference | shows bias |
| Standardised mean difference (SMD) | 1 | Covariate imbalance between arms | \|μ1−μ0\| / pooled sd, max over features | ↓ (< 0.1) |
| corr(τ̂_R, truth) | 2 | Pearson correlation of estimated and true renewal effect | synthetic check | ↑ |
| RMSE τ_R | 2 | Root mean squared error of the effect estimate | synthetic check | ↓ |
| corr(τ̂_margin, truth) | 2 | Same on the composed net-margin effect | synthetic check | ↑ |
| CI coverage | 2 | Share of customers whose true τ_R is inside the model's 95% interval | synthetic check | ≈ 95% |
| Train time | 2 | Wall-clock fit time | timer around `fit` | ↓ |
| Qini coefficient | 3 | Area between the observed cumulative-gain curve (customers ordered by predicted τ_margin) and the random-targeting line, in net-margin $ | RCT test, bootstrap CI | ↑ |
| AUUC | 3 | Area under the cumulative uplift curve | RCT test | ↑ |
| Qini (renewal) | 3 | Same for renewal outcome instead of margin | RCT test | ↑ |
| Decile calibration | 3 | Mean predicted vs observed treated-minus-control margin per decile | RCT test | predicted ≈ observed |
| Validation π\* lift | 3 | DR-OPE lift of π\* on `rct_val` (selection criterion) | DR-OPE | ↑ |
| IPS value | 3 | Inverse-propensity estimate of a policy's value (cross-check of DR-OPE) | e = 0.5 on RCT | ↑ |
| Funnel counts | 4 | Customers passing each guardrail | counts | context |
| Ghost-held-out count | 4 | Otherwise-eligible customers withheld by the hash bucket | `holdout_audit.jsonl` | ≈ 5% |
| Regex audit accuracy | 5 | Correct pass/fail calls on labelled copy | 7 probe strings | ↑ |
| Portfolio net margin / ROI | 6 | Policy results scaled to all 50,000 customers at a chosen depth | `/policy/simulate` | ↑ |

### 7.3 Model comparison in detail

Five models answer the same question (what does the offer do to this customer's renewal?) with different machinery. All share one interface and the same guardrails, so the comparison isolates the estimator.

#### 7.3.1 Scorecard across the flow

| Stage | Metric | DragonNet ⭐ | TARNet | X-Learner | DR-Learner | CausalForestDML |
|---|---|---|---|---|---|---|
| 2 Training | Train time (s) | 65 | 54 | 30 | 61 | **12** |
| 2 Recovery | corr(τ̂_R, truth) | **0.972** | 0.971 | 0.909 | 0.825 | 0.954 |
| 2 Recovery | RMSE τ_R ↓ | **0.034** | **0.034** | 0.064 | 0.093 | 0.043 |
| 2 Recovery | corr(τ̂_margin, truth) | **0.982** | 0.981 | 0.948 | 0.922 | 0.974 |
| 2 Uncertainty | 95% CI coverage | 94% | **95%** | 82% | 82% | 89% |
| 3 Ranking | Qini, net margin $ | 10,492 | 10,545 | 10,499 | 10,298 | **10,546** |
| 3 Ranking | Qini 95% CI | 9,274–11,694 | 9,353–11,816 | 9,326–11,717 | 9,019–11,492 | 9,278–11,800 |
| 3 Ranking | AUUC $ | −4,659 | −4,551 | −4,613 | −5,046 | **−4,546** |
| 3 Ranking | Qini on renewal | 112 | 111 | **123** | 118 | 112 |
| 3 Selection | Validation π\* lift ($/cust) | **0.851** | 0.661 | 0.752 | 0.550 | 0.804 |
| 4 Guardrails | Customers offered | 16.2% | 13.1% | 12.0% | 8.8% | 17.3% |
| 4 Guardrails | Cannibalised margin $ ↓ | 10,711 | 8,488 | 7,843 | **5,782** | 11,933 |
| Flow | Test π\* lift ($/cust) | 0.948 | 0.938 | 0.712 | 0.604 | **0.980** |
| Flow | Test lift 95% CI | 0.30–1.58 | 0.37–1.50 | 0.23–1.23 | 0.18–1.03 | 0.33–1.61 |
| Flow | Total on test cohort $ | 6,571 | 6,507 | 4,935 | 4,186 | **6,798** |
| Flow | ROI | 0.34 | **0.43** | 0.32 | 0.35 | 0.32 |
| Flow | Oracle on same customers | 0.76 | 0.64 | 0.54 | 0.40 | **0.81** |

*Selected model.* ⭐ = DragonNet. Best value per row in bold. Cannibalised margin is lower for models that treat fewer customers, so read it together with the offer rate and lift.

#### 7.3.2 Reading the comparison

1. **Ranking is a statistical tie.** All five Qini intervals overlap almost entirely (≈ 9.0k–11.8k). AUUC is negative for every model because the area is measured against doing nothing and a blanket offer loses money; what matters is the gap to random, which is the Qini. Models therefore differ in *how big* they think the effect is, not in *who comes first*.
2. **Effect-size accuracy separates the families.** DragonNet and TARNet recover the true effect almost perfectly (r ≈ 0.97, RMSE 0.034). CausalForestDML is close (0.954). The X-Learner (0.909) and especially the DR-Learner (0.825) are noisier, a plausible reason is that the doubly robust pseudo-outcome divides by propensities (clipped to [0.05, 0.95]), which inflates variance when the observational propensity varies a lot; I did not run an ablation to confirm it.
3. **Uncertainty honesty matters for guardrails.** The LCB rule uses each model's spread. Coverage near 95% (TARNet, DragonNet) means the bound is about as conservative as advertised; 82% (X, DR) means the bound is too optimistic, so those models would let some unreliable customers through if they were deployed.
4. **Noisier models treat fewer customers.** A wide interval pushes the lower bound below zero more often: DR-Learner offers to 8.8% and X-Learner to 12.0%, versus 16–17% for the more accurate models. Smaller reach explains their lower total lift here; it is not a sign that fewer offers are inherently better.
5. **Validation and test disagree on the winner, within noise.** On `rct_val` DragonNet leads (0.851 vs forest 0.804); on `rct_test` the forest is slightly ahead (0.980 vs 0.948). The test intervals overlap heavily (0.30–1.58 vs 0.33–1.61). Choosing the forest *after* seeing test numbers would be selection on the test set, so the pre-registered validation rule stands.
6. **Efficiency vs total value.** TARNet has the highest ROI (0.43) because it offers to fewer customers at a similar per-customer gain; the forest has the highest total ($6,798). Which is "better" depends on whether the objective is efficiency or absolute margin.

#### 7.3.3 Per-model profile

| Model | Idea in one line | Strengths seen here | Weaknesses seen here | Use when |
|---|---|---|---|---|
| **DragonNet** | One shared representation feeds a propensity head and two outcome heads; targeted regularisation (learnable ε) debiases the effect | Best recovery (r 0.972), RMSE 0.034, highest validation value, 94% coverage | Slowest (65 s); intervals are an empirical ensemble/MC-dropout spread, not a theorem | You want the best calibrated effect sizes and can afford GPU training |
| **TARNet** | Shared trunk, separate outcome heads, no propensity head | Almost identical accuracy (0.971), best coverage (95%), best ROI (0.43) | No propensity/regularisation signal; lower validation value (0.661) | You want a simpler neural baseline |
| **X-Learner** | Fit μ0, μ1; impute individual effects; blend the two effect models by propensity | Fast (30 s); handles unbalanced arms; best Qini on renewal (123) | RMSE 0.064; coverage 82%; offers to only 12% | Quick tabular baseline, interpretability of tree models |
| **DR-Learner** | Regress a doubly robust pseudo-outcome on features (cross-fitted) | Robust if either nuisance model is right; conceptually clean | Highest variance (r 0.825, RMSE 0.093); coverage 82%; lowest lift | Nuisance models are uncertain and variance can be tolerated |
| **CausalForestDML** | Orthogonalise Y and T with cross-fitted XGBoost, then an honest causal forest | Fastest (12 s); principled `effect_interval`; best test lift (0.980) | Coverage 89%; lost on validation; its larger reach (17.3%) gives the most cannibalised margin ($11,933) | You need speed and a classical interval; verify coverage on real data |

#### 7.3.4 The same customers through all five models

Estimated renewal effect τ̂_R ± 1.96σ against the synthetic truth (test cohort):

| Customer | Truth τ_R | DragonNet | TARNet | X-Learner | DR-Learner | CausalForestDML |
|---|---|---|---|---|---|---|
| A · Persuadable | +0.293 | +0.315 ± 0.063 | +0.302 ± 0.079 | +0.418 ± 0.158 | +0.367 ± 0.209 | +0.313 ± 0.036 |
| C · Sleeping Dog | −0.120 | −0.100 ± 0.139 | −0.113 ± 0.123 | −0.079 ± 0.113 | −0.094 ± 0.236 | −0.080 ± 0.084 |
| B · Sure Thing | +0.013 | −0.011 ± 0.052 | −0.007 ± 0.031 | −0.021 ± 0.064 | −0.059 ± 0.149 | +0.007 ± 0.048 |

All five give A a clearly positive, C a negative and B a near-zero effect, so the *decision* for these customers is the same under every model. They differ in interval width: the forest is tightest for A (±0.036), the DR-Learner widest (±0.209). A wider interval lowers the LCB and makes the guardrail more cautious.

#### 7.3.5 Model selection rule and its history

* **Rule used for the shipped model:** highest DR-OPE net-margin lift of π\* on the RCT-**validation** cohort. Result: DragonNet (0.851), then forest (0.804), X-Learner (0.752), TARNet (0.661), DR-Learner (0.550).
* **Original rule:** highest validation Qini. It picked the X-Learner (validation Qini 4,815 vs DragonNet 4,749, a difference inside noise) despite its worse calibration and coverage.
* **Why it changed:** the deployed decision depends on effect *magnitudes* (it multiplies τ_R by margin and cost), so a rule that rewards magnitudes is more relevant than one that rewards only order. The change was made *after* seeing the first result, so it is **post hoc**; it is disclosed here and in the deck. The test cohort was not used for selection under either rule.

#### 7.3.6 Choosing in practice

| Situation | Recommendation |
|---|---|
| Best effect calibration, GPU available | DragonNet |
| Need an interpretable-ish, quick baseline | X-Learner or CausalForestDML |
| Want a classical statistical interval and speed | CausalForestDML (check coverage on real data) |
| Priority is campaign efficiency (ROI) | TARNet or DragonNet with a stricter LCB |
| Little confidence in nuisance models | DR-Learner, accepting higher variance |
| Not sure | Train all five (≈ 4 min on the GPU), compare on the RCT validation cohort, keep the ghost holdout running |

### 7.4 Policy comparison (best model, DragonNet)

DR-OPE vs sending nothing:

| Policy | Treated | Net margin lift $/customer (95% CI) | Total on test cohort | ROI | Margin given to baseline renewers |
|---|---|---|---|---|---|
| Blanket 20% discount | 100% | **−7.31** (−8.16, −6.43) | −$50,662 | −0.57 | $76,635 |
| Churn-risk targeting | 55% | +0.26 (−0.46, +0.98) | +$1,796 | 0.06 | $20,956 |
| Naive uplift (τ̂_R > 0) | 53% | +0.22 (−0.52, +1.03) | +$1,508 | 0.04 | $25,013 |
| **Margin-aware π\*** | **16%** | **+0.95** (+0.30, +1.58) | **+$6,571** | **0.34** | **$10,711** |

What each policy does and why it behaves this way:

| Policy | Rule | Why it loses or wins |
|---|---|---|
| Blanket | offer everyone | Pays 35% Sure Things and harms 12% Sleeping Dogs: cost exceeds gain |
| Churn-risk | offer if P(renew\|no offer) ≤ 0.5 | Mixes Persuadables with Lost Causes and Sleeping Dogs; ignores whether an offer changes behaviour |
| Naive uplift | offer if τ̂_R > 0 | Ignores incentive cost and uncertainty, so thin or noisy gains are paid for |
| Margin-aware π\* | τ_margin > 0, LCB, margin floor, ghost holdout | Offers only where the gain is large, reliable and affordable |

Paired bootstrap of the *difference* π\* − alternative: vs blanket **+8.31** (7.67, 8.95); vs churn-risk **+0.74** (0.30, 1.20); vs naive uplift **+0.83** (0.30, 1.33); all CIs exclude 0.
The unpaired per-policy intervals above overlap with the churn-only and naive policies; the paired comparison is the right test. An oracle that knows the true τ_margin would earn +0.76 on the same customers, so the +0.95 estimate is within sampling noise of it (not a claim of beating the oracle).

### 7.5 Portfolio simulator

All 50k customers, model-estimated; `POST /api/v1/policy/simulate`, margin floor 15%, LCB 95%, ghost 5%:

| Discount | Blanket net margin | Churn-only | Naive uplift | **Margin-aware** (treated) | ROI | % of baseline margin | Cannibalised margin saved vs blanket |
|---|---|---|---|---|---|---|---|
| 10% | −$129,381 | +$62,749 | +$77,900 | **+$88,869** (22%) | 1.02 | +7.4% | $222,035 |
| 20% | −$387,245 | +$6,598 | +$8,953 | **+$45,578** (15%) | 0.35 | +3.8% | $487,891 |

**Not reproduced:** the brief mentions "+15–25% incremental net retention revenue". In this simulation the margin-aware policy adds about **+4% of baseline portfolio margin at 20% off and about +7% at 10% off**; I did not tune the data to hit a target. Shallower discounts are better here because margin is eroded less per redeemer. Off-20% depths rest on the dose-response assumption (section 9).

### 7.6 Metrics at every stage of the end-to-end flow

| Stage | Flow | Stage metrics (this run) | Worked examples |
|---|---|---|---|
| 1 Data & features | generator → RCT/observational assignment → raw logs → 10 features + M, G, C → splits | 50,000 customers; archetype mix 25/35/28/12; naive observed effect **−25.5%** vs true **+6.4%**; treated share 35.2%; RCT max SMD 0.023 | A and B: raw log fields → engineered features (basket $119 → margin 68.6%, elasticity 1.88, M = $81.71, C = $23.81, …) |
| 2 Training (GPU) | nuisance → DragonNet/TARNet → X/DR-Learner → CausalForestDML → select | DragonNet 65 s, r 0.972, RMSE 0.034, coverage 94% (all models in 7.3.1) | A, C, B across five models (7.3.4) |
| 3 Evaluation (RCT) | score → Qini/AUUC → deciles → DR-OPE of 4 policies | Qini 10,492; π\* +$0.95/cust vs blanket −$7.31/cust | Decile 1: predicted +$7.55, observed +$5.60 (±5.54); decile 10: predicted −$27.55, observed −$28.17 (±2.35) |
| 4 Guardrails | quadrant → τ_margin > 0 → LCB → margin floor → ghost holdout → decision | funnel on 6,934: 1,573 → 1,180 → 1,180 → **1,120 offers (16.2%)**; 60 ghost-held out; all offers are Persuadables (61.6% of that quadrant) | A SEND ($8.31, LCB $5.27); B SUPPRESS (−$18.89); C SUPPRESS (−$12.27); D SUPPRESS (+$1.73, LCB −$0.74) |
| 5 Copy & compliance | approved Persuadable → LLM → regex audit → LLM reviewer → ship or template | regex audit 7/7 probe strings; local LLM online | compliant 20%-off copy passes; "30% off … biggest discount ever" rejected |
| 6 Serving & portfolio | `/score/single` → `/score/batch` → `/policy/simulate` → 50k GPU simulation | π\* +7.4% of baseline margin at 10% off, +3.8% at 20% | 10% off: π\* +$88,869 vs blanket −$129,381; 20% off: π\* +$45,578 vs blanket −$387,245 |

The "overall pipeline result" header of Tab 6 summarises the run (best model, π\* and blanket lift per customer, offer rate, ROI, cannibalised margin saved) and shows the guardrail funnel chart.

Figures (300 DPI) in `outputs/plots/`: `qini_and_uplift_curves.png`, `decile_calibration.png`, `policy_comparison.png`, `model_benchmark.png`, `quadrant_segmentation.png`, `dragonnet_training_curve.png`.

### 7.7 Streamlit app (full-height screenshots from `run_e2e.sh`, in `outputs/screenshots/`)

| Tab | Screenshot |
|---|---|
| 1 · Executive KPI & policy simulator | ![](outputs/screenshots/tab1_executive_kpi.png) |
| 2 · Uplift curves & model benchmarks | ![](outputs/screenshots/tab2_uplift_benchmarks.png) |
| 3 · Quadrants & guardrail explorer | ![](outputs/screenshots/tab3_quadrants.png) |
| 4 · Customer inspector & Qwen3-VL studio | ![](outputs/screenshots/tab4_inspector_qwen.png) |
| 5 · Methodology & API docs | ![](outputs/screenshots/tab5_methodology_api.png) |
| 6 · **End-to-end flow & metrics** | ![](outputs/screenshots/tab6_end_to_end_flow.png) |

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
