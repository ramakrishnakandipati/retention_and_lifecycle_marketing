# Proactive Churn Prevention via Time-to-Event (Survival) Modeling

GPU-accelerated survival analytics for **hotel loyalty** and **subscription retail**. Instead of asking *"will this customer churn?"*, the system answers **when** risk rises, **whether** saving the customer is profitable, and **what** to say, with a local LLM that is optional and never changes a decision.

- **Models (6 families + ensemble):** Cox PH (lifelines), Random Survival Forest (scikit-survival), XGBoost-GPU `survival:cox` / `survival:aft`, DeepSurv and DeepHit (PyTorch CUDA + AMP), and an IBS-weighted, calibrated ensemble.
- **Decision engine:** trigger rule + net-margin guardrail, four lifecycle quadrants, budget-capped targeting, and a policy simulator against a naive baseline.
- **Serving:** Flask API with Swagger (`/apidocs`) and a 6-tab Streamlit workbench (tab 6 is an end-to-end flow walkthrough).
- **LLM:** `qwen3-vl-30b-a3b-instruct` through an OpenAI-compatible endpoint (default `http://127.0.0.1:1234/v1`), with deterministic offline fallbacks.
- **Verification:** 20 pytest tests, 11 Playwright UI checks, one-command `run_e2e.sh`, and a 54-slide presentation in [`presentation/`](presentation/).

> All data is **synthetic**. Every KPI below is measured on a held-out test set against the generator's known hazards and *assumed* offer effects. They demonstrate the method; they are not production evidence.

## Table of contents
1. [Quickstart](#1-quickstart)
2. [Architecture](#2-architecture)
3. [End-to-end flow, stage by stage](#3-end-to-end-flow-stage-by-stage)
4. [Metrics: definitions and scorecard](#4-metrics-definitions-and-scorecard)
5. [Model comparison in detail](#5-model-comparison-in-detail)
6. [Guardrail policy results](#6-guardrail-policy-results)
7. [Worked scenarios (Streamlit tab 6)](#7-worked-scenarios-streamlit-tab-6)
8. [Serving: API and Streamlit](#8-serving-api-and-streamlit)
9. [Key equations](#9-key-equations)
10. [Testing and verification](#10-testing-and-verification)
11. [Honest notes and limitations](#11-honest-notes-and-limitations)
12. [Benchmark block and screenshots (auto-generated)](#12-benchmark-block-and-screenshots-auto-generated)

---

## 1. Quickstart
```bash
pip install -r requirements.txt
bash run_e2e.sh                             # data -> train -> eval -> pytest -> API+UI+Playwright -> README update (add --quick for ~1 min smoke run)
python -m src.pipeline.train_and_evaluate   # pipeline only
python -m api.app                           # API on :5000  (Swagger at /apidocs)
streamlit run app/streamlit_app.py          # UI on :8501
python presentation/build_deck.py           # rebuild the PowerPoint from the latest outputs
```
Environment variables: `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `CHURN_OUTPUT_DIR`, `CHURN_XGB_INFER_DEVICE`.
Everything is written to `outputs/` (`data`, `models`, `plots`, `feature_visualizations`, `metrics`, `screenshots`, `logs`).

**Repository layout**

| Path | Purpose |
|---|---|
| `config/config.yaml` | single source of truth: seed, data size, hyperparameters, thresholds, offers, LLM endpoint |
| `src/data/` | synthetic Weibull proportional-hazards generator with ground-truth counterfactuals |
| `src/features/` | velocity features, sentiment, train-fit preprocessor |
| `src/models/` | Cox, RSF, XGBoost-GPU, DeepSurv/DeepHit, ensemble and calibrator |
| `src/evaluation/` | Harrell/Uno C-index, AUC(t), IPCW Brier, IBS, calibration |
| `src/decision_engine/` | guardrails, quadrants, policy simulator, Pareto frontier |
| `src/pipeline/` | `train_and_evaluate.py`, shared `inference.py` service, README updater |
| `api/`, `app/` | Flask + Swagger API, Streamlit workbench |
| `tests/` | pytest suite and Playwright UI verification |
| `docs/` | math, architecture and API reference |
| `presentation/` | PowerPoint deck and its build script |

---

## 2. Architecture

### 2.1 System view
Five layers share one inference service, so the API, the UI and the tests all see exactly the same models and rules.

```mermaid
flowchart TB
  subgraph DATA["Layer 1 - Data and features"]
    G["synthetic_generator<br/>50k right-censored episodes"] --> F["survival_features<br/>velocity features"]
    LLM[("Local LLM<br/>qwen3-vl-30b-a3b")] -. "ticket sentiment" .-> F
    F --> P["FeaturePreprocessor<br/>z-score fit on train only"]
  end
  subgraph MODELS["Layer 2 - Survival models"]
    P --> M1["Cox PH"]
    P --> M2["RSF"]
    P --> M3["XGBoost GPU<br/>Cox / AFT"]
    P --> M4["DeepSurv / DeepHit<br/>CUDA + AMP"]
    M1 & M2 & M3 & M4 --> E["Ensemble + calibration"]
  end
  subgraph EVAL["Layer 3 - Evaluation"]
    E --> X["C-index, AUC t, IBS,<br/>calibration"]
  end
  subgraph DECIDE["Layer 4 - Decision engine"]
    E --> D["Guardrails<br/>trigger + margin test"]
    D --> Q["4 quadrants<br/>+ offer + tenure lift"]
    Q --> SIM["Policy simulator<br/>vs naive baseline"]
  end
  subgraph SERVE["Layer 5 - Serving"]
    R[("outputs/models<br/>+ registry.json")] --> S["SurvivalService"]
    S --> API["Flask API + Swagger :5000"]
    S --> UI["Streamlit :8501"]
  end
  E --> R
  D --> S
```

### 2.2 Components and responsibilities

| Component | File | Responsibility | Key outputs |
|---|---|---|---|
| Generator | `src/data/synthetic_generator.py` | Draw latent Weibull-PH event times, apply random + administrative censoring tuned to about 32%, store true counterfactual survival | episodes, `true_lp`, `true_shape`, `true_sens` |
| Features | `src/features/survival_features.py` | Turn raw event/email/app/points/ticket data into 13 model features | feature frame, `FEATURE_COLS` |
| Preprocessor | same | z-score fit on the training split only | `preprocessor.joblib` |
| Base model | `src/models/base.py` | Shared interface: `predict_survival_function`, `predict_hazard`, `hazard_slope`, Breslow baseline | S(t), h(t) |
| Model zoo | `src/models/*.py` | Six model families behind the same interface | `models/*.joblib/json/pt` |
| Ensemble | `ensemble_calibrator.py` | Weights proportional to 1/IBS_val^2 and power calibration S^gamma | blended S(t) |
| Metrics | `src/evaluation/survival_metrics.py` | Uno and Harrell C, AUC(t), IPCW Brier, IBS, decile calibration | `model_comparison.json` |
| Guardrails | `src/decision_engine/guardrails.py` | Trigger rule, margin test, quadrants, tenure lift, policy simulation | decisions, `guardrail_simulation.json` |
| Service | `src/pipeline/inference.py` | Load models once; predict, recommend, simulate, trace a customer through every stage | used by API, UI, tests |
| LLM client | `src/utils/llm_client.py` | Sentiment, offer copy, narrative; always has a rule/template fallback | `source: llm or fallback` |

### 2.3 Inference sequence (one recommendation request)
```mermaid
sequenceDiagram
  participant C as Client
  participant A as Flask API
  participant V as pydantic
  participant S as SurvivalService
  participant L as Local LLM
  participant G as Guardrails
  C->>A: POST /api/v1/decision/recommend
  A->>V: validate payload
  V-->>A: 422 if invalid
  A->>S: recommend(records)
  S->>L: score ticket sentiment (3 s timeout)
  L-->>S: score, or timeout -> lexicon fallback
  S->>S: featurize + standardise
  S->>G: S(t), h(t), pLTV
  G-->>S: quadrant, offer, net margin, tenure lift
  S->>L: write outreach copy
  L-->>S: copy, or template fallback
  S-->>A: recommendation + source flags
  A-->>C: 200 JSON (audit-logged)
```

### 2.4 Fallbacks and failure modes
| Situation | Behaviour |
|---|---|
| CUDA unavailable | PyTorch and XGBoost run on CPU; status shown in `/health` and logs |
| LLM unreachable or slow | lexicon sentiment, templated copy and narrative; responses carry `source: "fallback"` |
| Models not trained | API returns 503 with a clear message; Streamlit shows setup instructions |
| Invalid payload | API returns 422 with field-level errors |
| XGBoost inference inside Streamlit | defaults to CPU (`CHURN_XGB_INFER_DEVICE`), because CUDA inference crashed the script thread; training still uses GPU |
| RAPIDS/cuDF | not required; GPU work uses PyTorch tensors and XGBoost-CUDA |

More diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 3. End-to-end flow, stage by stage

### 3.0 Master flow
```mermaid
flowchart LR
  S1["1 Data<br/>generate + split"] --> S2["2 Features<br/>velocity + sentiment"]
  S2 --> S3["3 Train<br/>6 model families"]
  S3 --> S4["4 Evaluate<br/>C, AUC t, IBS, calibration"]
  S4 --> S5["5 Ensemble<br/>weights + gamma"]
  S5 --> S6["6 Decide<br/>guardrails + quadrants"]
  S6 --> S7["7 Act<br/>offer + LLM copy"]
  S7 --> S8["8 Serve + verify<br/>API, UI, tests"]
```

| Stage | Input | Output | Stage-level metric |
|---|---|---|---|
| 1 Data | config (n, seed, censoring target) | train/val/test parquet, ground truth | censoring rate 32.0%, n = 50,000 |
| 2 Features | raw episodes | 13-column feature matrix | Cox Uno C 0.718 (feature strength), 10 of 13 features significant |
| 3 Train | features, durations, events | 6 fitted models | train seconds (0.7 to 28.4 s), device |
| 4 Evaluate | S(t), risk on test set | metric tables, plots | Uno C, Harrell C, AUC(t), IBS |
| 5 Ensemble | validation S(t) | weights, gamma, blended S(t) | ensemble Uno C 0.7215, gamma 1.00 |
| 6 Decide | S(30), S(90), hazard slope, pLTV | quadrant, offer, net margin | quadrant mix 19% / 37% / 37% / 6% |
| 7 Act | decision + drivers | offer, tenure lift, outreach copy | tenure lift 18.1% (targeted), net margin $24,454 |
| 8 Serve | trained models | API, Streamlit, screenshots | 20/20 tests, 11/11 UI checks |

### Stage 1 - Data generation
The generator produces **50,000 episodes** (about 22k hotel, 28k retail) from a Weibull proportional-hazards model with a seasonal term and a heterogeneous offer response per customer. Random censoring is uniform on [10, c_max], with c_max bisected so that **32%** of episodes are censored. The true counterfactual survival under each offer is stored, which lets the policy simulator measure *real* uplift.

```mermaid
flowchart LR
  A["Draw covariates z<br/>vertical, tier, tenure, season"] --> B["Linear predictor<br/>lp = beta.z (scaled)"]
  B --> C["Weibull event time T<br/>shape k, scale from lp"]
  C --> D["Censoring time C<br/>uniform 10..c_max"]
  D --> E["Observed t = min(T, C)<br/>event = T <= C"]
  E --> F["Stratified split<br/>70 / 15 / 15"]
  C -. "bisect c_max<br/>to hit 32%" .-> D
```
Steps: (1) sample behaviour and covariates, (2) compute latent hazard, (3) draw event time, (4) draw censoring time and calibrate to 32%, (5) store ground-truth `true_lp`, `true_shape`, `true_sens`, (6) stratified split by event.

### Stage 2 - Feature engineering
Raw signals become **velocity features**: *change over time*, not static levels.

```mermaid
flowchart LR
  R1["Event history<br/>current / previous / mean IPT"] --> F1["ipt_ratio<br/>ipt_acceleration"]
  R2["Email open rates<br/>30d vs 90d"] --> F2["email_open_velocity_ratio"]
  R3["14 daily app sessions"] --> F3["app_session_slope_14d<br/>vectorised OLS"]
  R4["Points balance, threshold,<br/>last redemption"] --> F4["points_redemption_dormancy_days<br/>points_to_reward_ratio"]
  R5["Ticket text + flag"] --> LLM{"Local LLM up?"}
  LLM -- yes --> F5["sentiment from LLM"]
  LLM -- no --> F6["lexicon sentiment"]
  F5 & F6 --> F7["post_stay_support_sentiment<br/>unresolved_ticket_flag"]
  F1 & F2 & F3 & F4 & F7 --> Z["13 features + z-score<br/>fit on train only"]
```

| Feature | What it captures | Cox HR per SD | Direction |
|---|---|---|---|
| `ipt_ratio` | time since last event vs the customer's usual gap | 1.34 | raises risk |
| `ipt_acceleration` | is the gap between visits or orders widening | 1.17 | raises risk |
| `email_open_velocity_ratio` | recent vs past email open rate | 0.79 | protective |
| `app_session_slope_14d` | 14-day trend of app sessions | 0.79 | protective |
| `points_redemption_dormancy_days` | days since points were redeemed | 1.10 | raises risk |
| `points_to_reward_ratio` | closeness to the next reward | 0.90 | protective |
| `post_stay_support_sentiment` | ticket sentiment, -1 to +1 | 0.87 | protective |
| `unresolved_ticket_flag` | an open support issue | 1.38 | raises risk |
| `is_hotel`, `loyalty_tier`, `tenure_months`, `season_sin/cos` | context | 0.87 to 1.01 | minor |

Bulk sentiment uses the lexicon for speed; the LLM scores a small sample and live requests. (In the last run the LLM endpoint timed out, so all training sentiment came from the lexicon.)

### Stage 3 - Model training
```mermaid
flowchart TD
  X["Train split"] --> C1["Cox PH<br/>penalised partial likelihood"]
  X --> C2["RSF<br/>100 trees, subsample 8000"]
  X --> C3["XGB-Cox GPU<br/>survival:cox + Breslow"]
  X --> C4["XGB-AFT GPU<br/>survival:aft normal"]
  X --> C5["DeepSurv GPU + AMP<br/>Cox NLL, AdamW, cosine LR"]
  X --> C6["DeepHit GPU + AMP<br/>NLL + ranking, 60 bins"]
  V["Validation split"] -. "early stopping<br/>on C-index" .-> C5
  V -. early stopping .-> C6
  C1 & C2 & C3 & C4 & C5 & C6 --> OUT[("outputs/models<br/>+ registry.json")]
```
All Cox-style models (Cox, XGB-Cox, DeepSurv) recover a baseline hazard with the **Breslow estimator** so they all produce a full S(t | x). XGB-AFT yields a parametric curve and DeepHit a discrete PMF over 60 bins plus a tail bin. See [section 5](#5-model-comparison-in-detail) for what each model is good at.

### Stage 4 - Evaluation
```mermaid
flowchart LR
  T["Test set n = 7,500"] --> P["Predict S(t|x) on a grid<br/>and risk score"]
  P --> M1["Harrell C and Uno C"]
  P --> M2["AUC t at 7..180 d"]
  P --> M3["IPCW Brier BS t -> IBS"]
  P --> M4["Calibration by decile<br/>vs Kaplan-Meier"]
  M1 & M2 & M3 & M4 --> J[("model_comparison.json / csv<br/>+ plots")]
```
Censoring-aware metrics (Uno C, IPCW Brier, AUC(t)) are used so censored customers are not mistaken for survivors. Definitions are in [section 4](#4-metrics-definitions-and-scorecard).

### Stage 5 - Ensemble and calibration
```mermaid
flowchart LR
  V["Validation IBS per model"] --> W["w_m proportional to 1 / IBS_val^2<br/>normalise to sum 1"]
  W --> B["S_ens = sum w_m * S_m"]
  B --> G["Choose gamma on validation<br/>S_cal = S_ens ^ gamma"]
  G --> O["Blended, calibrated S(t|x)"]
```
Weights came out near-equal (0.159 to 0.172) and gamma = 1.00, meaning the blend is already well calibrated. The best single model by IBS (**XGB-Cox**) is the one served by the API and UI.

### Stage 6 - Guardrail decision
```mermaid
flowchart TD
  IN["S(30), S(90), hazard slope, pLTV"] --> Q1{"S(30) >= 0.80 ?"}
  Q1 -- yes --> ST["SURE_THING<br/>suppress promo, free nudge"]
  Q1 -- no --> Q2{"S(30) < 0.25 and<br/>saving unprofitable ?"}
  Q2 -- yes --> LC["LOST_CAUSE<br/>block subsidy"]
  Q2 -- no --> Q3{"S(30) < 0.65 and<br/>hazard rising ?"}
  Q3 -- no --> WL["WATCHLIST<br/>re-score tomorrow"]
  Q3 -- yes --> Q4{"Any offer with<br/>net margin > 0 ?"}
  Q4 -- no --> WL
  Q4 -- yes --> PS["PROACTIVE_SAVE<br/>best-margin offer"]
```
Net-margin test per offer *a*: `[S(90)^m_a - S(90)] x pLTV > C_inc(a) + S(30) x C_cann(a)`, where `m_a` is the offer's hazard multiplier.

| Offer | Cost | Cannibalisation | Hazard multiplier m_a |
|---|---|---|---|
| Concierge Outreach | $4 | $0 | 0.95 |
| 500 Bonus Points | $6 | $2 | 0.89 |
| 10% Tiered Rebate | $15 | $6 | 0.80 |

| Quadrant | Rule | Action | Share of test set |
|---|---|---|---|
| PROACTIVE_SAVE | S(30) < 0.65, hazard rising, an offer passes | send the best-margin offer | 19.1% (1,432) |
| SURE_THING | S(30) >= 0.80 | suppress promo, zero-cost status nudge | 37.1% (2,782) |
| WATCHLIST | otherwise | no incentive, re-score daily | 37.4% (2,802) |
| LOST_CAUSE | S(30) < 0.25 and unprofitable | block high-cost subsidy | 6.5% (484) |

### Stage 7 - Action and concierge copy
```mermaid
flowchart LR
  D["Decision: quadrant, offer, drivers"] --> T["Top drivers from Cox<br/>beta_j * z_j"]
  T --> L{"LLM available?"}
  L -- yes --> C1["LLM-written outreach copy"]
  L -- no --> C2["Deterministic template<br/>keyed on top driver"]
  C1 & C2 --> OUT["Offer + copy + expected tenure lift<br/>+ net margin delta"]
```
Expected tenure lift is the trapezoid integral `integral[S(u)^m - S(u)] du` over 365 days. The LLM never decides *who* gets an offer; it only words the message.

### Stage 8 - Serving and verification
```mermaid
flowchart LR
  M[("trained models")] --> SV["SurvivalService"]
  SV --> A["Flask API<br/>5 endpoints"]
  SV --> U["Streamlit<br/>6 tabs"]
  A & U --> T["pytest 20 + Playwright 11"]
  T --> SC["screenshots -> README"]
```

---

## 4. Metrics: definitions and scorecard

### 4.1 What each metric means

| Metric | Question it answers | Range / better | Censoring-aware? |
|---|---|---|---|
| **Harrell C-index** | Among comparable pairs, does the higher-risk customer churn first? | 0.5 random, 1.0 perfect; higher | partly |
| **Uno C-index** | Same, with inverse-probability-of-censoring weights | higher | yes |
| **AUC(t)** | At horizon *t*, how well do risk scores separate churned-by-*t* from still-active? | higher | yes (IPCW) |
| **Brier score BS(t)** | Squared error of predicted S(t) at one time | 0 to 0.25 for a coin flip; lower | yes (IPCW) |
| **IBS** | BS(t) averaged over time: calibration plus sharpness | lower | yes |
| **Calibration by decile** | Predicted S(90) vs Kaplan-Meier observed per risk decile | points on the diagonal | yes |
| **Tenure lift** | Extra expected days of life from an action (RMST gain) | higher | ground truth |
| **Promo spend saved** | 1 - spend(survival policy) / spend(naive) | higher | n/a |
| **Realised net margin** | true survival gain x pLTV minus cost and cannibalisation | higher | ground truth |

C-index and AUC measure **ranking**; IBS also measures whether the **probabilities are right**. The guardrail multiplies probabilities by dollars, so IBS and calibration matter more here than raw ranking.

### 4.2 Scorecard (latest full run: 50,000 episodes, test n = 7,500)

| Level | Metric | Value |
|---|---|---|
| **Overall** | Uno C-index, served model (XGB-Cox) | 0.7213 |
| Overall | Integrated Brier Score | 0.1504 |
| Overall | Tenure lift among targeted customers | 18.1% (naive 22.5%) |
| Overall | Promo spend saved vs naive | 56.3% |
| Overall | Realised net margin | $24,454 (naive $8,800) |
| **Flow-level** (8 example customers) | Model agreement, S(30d) spread across 6 models | 0.05 to 0.31 |
| Flow-level | Risk percentile vs training scores | 18th to 98th |
| **Stage 1** | Censoring rate | 32.0% |
| **Stage 2** | Cox Uno C (feature-set strength) | 0.7179 |
| **Stage 3** | Mean AUC(t), 7 to 180 days | 0.7955 |
| **Stage 5** | Ensemble Uno C, gamma | 0.7215, 1.00 |
| **Stage 6** | Quadrant mix (save / sure / watch / lost) | 19% / 37% / 37% / 6% |
| **Stage 7** | Net margin per treated customer | $17.08 |

Pipeline wall-clock for the full run: about 228 s on an RTX 3090.

---

## 5. Model comparison in detail

### 5.1 Results (sorted by IBS; test set, n = 7,500)

| Model | Uno C | Harrell C | Mean AUC(t) | AUC 7d | AUC 30d | AUC 90d | AUC 180d | IBS | Train s | Latency ms / 1k | Device |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **XGB-Cox** | 0.7213 | 0.7283 | 0.7955 | 0.762 | 0.780 | 0.820 | 0.834 | **0.1504** | 1.5 | 2.4 | cuda |
| DeepSurv | 0.7212 | 0.7282 | 0.7953 | 0.763 | 0.780 | 0.820 | 0.832 | 0.1506 | 14.4 | 1.3 | cuda |
| Ensemble | **0.7215** | **0.7286** | **0.7958** | 0.763 | 0.781 | 0.820 | 0.832 | 0.1511 | 60.0 | 6,354.9 | mixed |
| Cox PH | 0.7179 | 0.7252 | 0.7920 | 0.761 | 0.779 | 0.814 | 0.826 | 0.1529 | 5.0 | **0.5** | cpu |
| XGB-AFT | 0.7201 | 0.7279 | 0.7949 | 0.765 | 0.781 | 0.818 | 0.827 | 0.1530 | **0.7** | 3.2 | cuda |
| RSF | 0.7161 | 0.7232 | 0.7895 | 0.756 | 0.775 | 0.814 | 0.825 | 0.1534 | 28.4 | 5,355.5 | cpu |
| DeepHit | 0.7195 | 0.7261 | 0.7927 | 0.758 | 0.777 | 0.818 | 0.832 | 0.1568 | 10.1 | 2.4 | cuda |

![Benchmark](outputs/plots/model_benchmark.png)

### 5.2 How to read the table
1. **Ranking is nearly a tie.** Uno C spans only 0.7161 to 0.7215 (a 0.005 spread). The data-generating process is proportional-hazards, so every family can recover the same ordering.
2. **IBS separates the models** more clearly (0.1504 to 0.1568). XGB-Cox and DeepSurv are best calibrated; DeepHit is worst, plausibly because its discretised PMF is coarser and its ranking loss slightly distorts survival probabilities (not isolated by an ablation).
3. **The ensemble wins ranking but not calibration.** It tops Uno C, Harrell C and mean AUC, yet its IBS (0.1511) is slightly worse than the best single model, so we serve the single best-IBS model and keep the ensemble as an offline benchmark.
4. **Discrimination grows with horizon.** AUC rises from about 0.76 at 7 days to about 0.83 at 180 days for every model: near-term churn is the hardest to call.
5. **Cost differs by orders of magnitude.** Tree and MLP models score 1,000 customers in a few milliseconds; the ensemble and RSF take seconds because they run six models or 100 trees on CPU.

### 5.3 Per-model notes

| Model | How it works | Strengths | Weaknesses | Use when |
|---|---|---|---|---|
| **Cox PH** | Linear log-hazard, penalised partial likelihood, Breslow baseline | interpretable hazard ratios with 95% CI, fastest inference, auditable | linear, proportional-hazards assumption | audit, explanation, baseline |
| **RSF** | Forest of survival trees, cumulative hazard per leaf | no PH assumption, captures interactions | slowest CPU inference, lowest C-index here | small data with non-linear effects |
| **XGB-Cox** | Boosted trees on the Cox objective, Breslow baseline | best IBS, trains in 1.5 s on GPU, fast | step-function baseline gives a jagged h(t) | **served model**; real-time scoring |
| **XGB-AFT** | Boosted trees on log-time with normal errors | fastest training, parametric smooth S(t) | distribution assumption | when you want a smooth parametric curve |
| **DeepSurv** | MLP trained on the Cox partial likelihood (AMP, AdamW, cosine LR) | matches XGB-Cox, learns non-linearities | slower training, needs tuning | large data, many features |
| **DeepHit** | Discrete-time PMF over 60 bins, NLL + ranking loss | no PH assumption, flexible shape | worst IBS here, discretised S(t) | competing risks or non-PH data |
| **Ensemble** | IBS-weighted blend + power calibration | best ranking | 6x inference cost, not best calibrated | nightly batch scoring |

### 5.4 Ensemble weights

| Model | Weight |
|---|---|
| DeepSurv | 0.172 |
| XGB-Cox | 0.171 |
| Cox PH | 0.166 |
| RSF | 0.166 |
| XGB-AFT | 0.166 |
| DeepHit | 0.159 |

Near-equal weights say no model dominates: most of the signal sits in the features. Gamma = 1.00 means no extra calibration was needed.

### 5.5 Models across the flow (S(30d) for eight real customers)
The same customers appear in Streamlit tab 6. "Spread" is max minus min S(30d) across the six model families.

| Customer | Quadrant | Cox PH | RSF | XGB-Cox | XGB-AFT | DeepSurv | DeepHit | Spread |
|---|---|---|---|---|---|---|---|---|
| hotel 19813 | PROACTIVE_SAVE | 0.54 | 0.47 | 0.52 | 0.45 | 0.51 | 0.61 | 0.16 |
| hotel 42914 | SURE_THING | 0.90 | 0.90 | 0.87 | 0.90 | 0.86 | 0.86 | 0.05 |
| hotel 41800 | WATCHLIST | 0.75 | 0.69 | 0.73 | 0.69 | 0.75 | 0.79 | 0.09 |
| hotel 1783 | LOST_CAUSE | 0.14 | 0.20 | 0.13 | 0.12 | 0.18 | 0.43 | 0.31 |
| retail 39801 | PROACTIVE_SAVE | 0.56 | 0.57 | 0.57 | 0.46 | 0.49 | 0.60 | 0.14 |
| retail 48629 | SURE_THING | 0.80 | 0.82 | 0.87 | 0.93 | 0.85 | 0.79 | 0.13 |
| retail 15652 | WATCHLIST | 0.72 | 0.60 | 0.67 | 0.65 | 0.70 | 0.71 | 0.12 |
| retail 37024 | LOST_CAUSE | 0.10 | 0.17 | 0.10 | 0.09 | 0.09 | 0.38 | 0.29 |

Models agree most on healthy customers (spread 0.05) and diverge most on lost causes (spread up to 0.31), where DeepHit is the outlier. The spread works as a free confidence flag.

![Calibration at 90 days](outputs/plots/calibration_90d.png)

---

## 6. Guardrail policy results

Survival-guarded targeting versus a **naive baseline** (anyone with 30-day churn probability above 35% gets a blanket 15% discount):

| Policy | Targeted | Spend | Realised net margin | Tenure lift (targeted) | Tenure lift (portfolio) |
|---|---|---|---|---|---|
| Survival margin-guarded | 1,432 | $21,210 | $24,454 | 18.1% | 1.59% |
| Naive binary churn | 2,695 | $48,510 | $8,800 | 22.5% | 3.02% |

**Reading it:** the guarded policy treats 47% fewer customers, spends **56.3% less** and earns **2.8x** the realised net margin. The naive rule gets a higher lift per treated customer and a higher portfolio lift because it simply treats more people, but it pays 2.3x the spend for roughly a third of the net margin. The spend-vs-margin frontier below shows the guarded policy dominating across budgets.

![Frontier](outputs/plots/uplift_frontier.png)

---

## 7. Worked scenarios (Streamlit tab 6)

Tab 6 runs real held-out customers through every stage and shows the stage metric beside each result. Pick a vertical and a quadrant; all eight customers are summarised here.

| Vertical | Customer | pLTV | S(30d) | Quadrant | Offer | Tenure lift | Net margin | Observed (untreated) |
|---|---|---|---|---|---|---|---|---|
| hotel | 19813 | $289 | 51.9% | PROACTIVE_SAVE | 500 Bonus Points | 4.7 d | $1.62 | churned @ 12d |
| hotel | 42914 | $781 | 87.5% | SURE_THING | none | 0 | $0 | churned @ 101d |
| hotel | 41800 | $545 | 72.5% | WATCHLIST | none | 0 | $0 | censored @ 48d |
| hotel | 1783 | $1,648 | 12.7% | LOST_CAUSE | none | 0 | $0 | churned @ 25d |
| retail | 39801 | $246 | 57.3% | PROACTIVE_SAVE | 500 Bonus Points | 5.5 d | $1.47 | churned @ 30d |
| retail | 48629 | $249 | 87.3% | SURE_THING | none | 0 | $0 | churned @ 23d |
| retail | 15652 | $387 | 67.3% | WATCHLIST | none | 0 | $0 | censored @ 24d |
| retail | 37024 | $202 | 10.3% | LOST_CAUSE | none | 0 | $0 | churned @ 3d |

**Scenario A - hotel customer 19813 (PROACTIVE_SAVE).** Longer-than-usual gap (IPT ratio 2.0, +1.42 SD) is the main risk driver; engagement signals are healthy. Six models put S(30d) between 0.45 and 0.61 (served model 51.9%, 79th risk percentile). Hazard is rising and below tau = 0.65, and only *500 Bonus Points* clears the margin test ($1.62), so it is sent with templated copy: +4.7 days expected tenure. Untreated, this customer churned at day 12.

**Scenario B - hotel customer 1783 (LOST_CAUSE).** High-value ($1,648) but S(30d) is only 12.7%: unresolved complaint, negative sentiment (-0.80) and a long gap. No offer's expected gain beats its cost, so the engine blocks the subsidy and sends a no-cost message. Models disagree most here (spread 0.31), a flag worth a human look.

**Scenario C - retail customer 39801 (PROACTIVE_SAVE).** Dormant points (140 days, +1.90 SD) and a declining app trend drive risk. S(30d) = 57.3%; *500 Bonus Points* is again the only profitable tier ($1.47 net, +5.5 days).

Screenshots of these flows are in [section 12](#12-benchmark-block-and-screenshots-auto-generated).

---

## 8. Serving: API and Streamlit

**API endpoints** (Swagger at `http://127.0.0.1:5000/apidocs`, reference in [docs/API_REFERENCE.md](docs/API_REFERENCE.md))

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | model versions, GPU status, LLM availability and fallback state |
| `/api/v1/predict/survival` | POST | S(t), h(t) at 7/14/30/60/90/180 days, median lifetime, risk percentile (single or batch) |
| `/api/v1/decision/recommend` | POST | quadrant, offer, tenure lift, net margin, top drivers, outreach copy |
| `/api/v1/simulate/policy` | POST | guardrail policy vs naive baseline for a given tau_seg and budget |
| `/api/v1/metrics` | GET | model comparison and guardrail simulation |

Bad payloads return 422, missing models 503, and every request is audit-logged to `outputs/logs/api_audit.log`.

**Streamlit tabs**

| Tab | What it shows |
|---|---|
| 1 Overview & Methodology | KPI tiles, architecture graph, executive narrative, LaTeX methodology |
| 2 Cohort Exploration | Kaplan-Meier by vertical / IPT / dormancy / sentiment, Cox hazard ratios, feature histograms |
| 3 Model Benchmark | side-by-side metric table, bar charts, AUC(t), calibration |
| 4 Survival Simulator & Concierge | sliders and ticket text to S(t), h(t), quadrant, offer copy |
| 5 Policy & Budget Optimizer | tau_seg slider, budget cap, Pareto frontier, campaign CSV export |
| 6 End-to-End Flow | eight real customers through stages 1 to 6 with stage metrics |

---

## 9. Key equations
$$S(t \mid \mathbf{x}) = \exp\left(-\int_0^t h(u \mid \mathbf{x})\,du\right),\qquad h(t\mid\mathbf x)=-\frac{d}{dt}\ln S(t\mid\mathbf x),\qquad H(t\mid\mathbf x)=-\ln S(t\mid\mathbf x)$$

$$h(t \mid \mathbf{x}_i) = h_0(t)e^{\boldsymbol{\beta}^\top \mathbf{x}_i},\qquad \ell(\boldsymbol{\beta}) = \sum_{i: \delta_i = 1} \Big[ \boldsymbol{\beta}^\top \mathbf{x}_i - \ln \sum_{j \in \mathcal{R}(t_i)} e^{\boldsymbol{\beta}^\top \mathbf{x}_j} \Big]$$

$$\mathcal{L}_{\text{DeepSurv}}(\theta) = -\frac{1}{N_{\delta=1}} \sum_{i: \delta_i = 1} \Big( g_\theta(\mathbf{x}_i) - \ln \sum_{j \in \mathcal{R}(t_i)} e^{g_\theta(\mathbf{x}_j)} \Big) + \lambda \|\theta\|_2^2,\qquad \ln T_i = \mu + f_\theta(\mathbf{x}_i) + \sigma \epsilon_i$$

$$C = \frac{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\mathbb{I}(\hat{r}_i > \hat{r}_j)\,\delta_i}{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\delta_i},\qquad \text{IBS} = \frac{1}{t_{\max}} \int_0^{t_{\max}} \text{BS}(t)\,dt$$

$$\text{Trigger}_i(t) = \mathbb{I}\big(\hat{S}(t \mid \mathbf{x}_i) < \tau_{\text{seg}}\big) \land \mathbb{I}\Big(\tfrac{\partial \hat{h}}{\partial t} > 0\Big),\qquad \Delta \hat{S}_i \cdot \widehat{\text{pLTV}}_i > C_{\text{inc}}(a_i) + \hat{S}\cdot C_{\text{cann}}(a_i)$$

$$\Delta \mathbb{E}[T_i \mid a_i] = \int_0^{T_{\max}} \Big(\hat{S}(u \mid \mathbf{x}_i, \text{do}(a_i)) - \hat{S}(u \mid \mathbf{x}_i, \text{do}(0))\Big)\,du$$

Derivations: [docs/MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md).

---

## 10. Testing and verification

| Layer | Tool | Result |
|---|---|---|
| Unit and integration | pytest (`tests/test_survival_pipeline.py`) | **20 / 20 pass**: censoring rate, Cox NLL vs a reference, Breslow baseline, GPU tensor shapes, guardrail inequalities, quadrant exclusivity, all API endpoints, LLM offline fallback, flow trace |
| UI | Playwright (`tests/verify_ui_playwright.py`) | **11 / 11 pass**: Swagger lists all endpoints, live API calls, six Streamlit tabs, tab 4 / 5 / 6 interactions; saves the screenshots below |
| End to end | `bash run_e2e.sh` | env check, train, test, start API + UI, Playwright, README update, clean shutdown of only the processes it started |

---

## 11. Honest notes and limitations
- **Synthetic data.** KPIs depend on assumed offer effects in `config/config.yaml`. The 12-18% tenure and 30-45% spend targets were reported as measured, never forced; offer parameters and the naive threshold were tuned once during development.
- **Cox is naturally competitive** because the generator is Weibull proportional-hazards. This benchmark is not evidence about real data.
- **Per-customer margins are small** by design: the guardrail only acts when the expected 90-day gain exceeds cost plus cannibalisation.
- **XGB-Cox hazard is a step function** (Breslow baseline), so h(t) looks jagged and drops to zero beyond the last observed event time.
- **XGBoost inference runs on CPU in Streamlit**; CUDA inference in the script thread crashed the process. Training stays on GPU.
- **LLM is optional.** It adds sentiment and copy but never changes a decision. In the last run its endpoint timed out, so sentiment came from the lexicon.
- **RAPIDS/cuDF is not used** (unsupported on native Windows).

---

## 12. Benchmark block and screenshots (auto-generated)
<!-- BENCHMARK:START -->
_Auto-generated by `run_e2e.sh` on 50,000 synthetic episodes (censoring 32.0%, device: NVIDIA GeForce RTX 3090)._

| Model | Uno C | Harrell C | Mean AUC(t) | IBS | Train s | Latency ms/1k |
|---|---|---|---|---|---|---|
| xgb_cox | 0.7213 | 0.7283 | 0.7955 | 0.1504 | 1.5 | 2.4 |
| deepsurv | 0.7212 | 0.7282 | 0.7953 | 0.1506 | 14.4 | 1.3 |
| ensemble | 0.7215 | 0.7286 | 0.7958 | 0.1511 | 60.0 | 6354.9 |
| cox_ph | 0.7179 | 0.7252 | 0.7920 | 0.1529 | 5.0 | 0.5 |
| xgb_aft | 0.7201 | 0.7279 | 0.7949 | 0.1530 | 0.7 | 3.2 |
| rsf | 0.7161 | 0.7232 | 0.7895 | 0.1534 | 28.4 | 5355.5 |
| deephit | 0.7195 | 0.7261 | 0.7927 | 0.1568 | 10.1 | 2.4 |

Best model by IBS: **xgb_cox**.

**Guardrail policy vs. naive 30-day churn threshold (measured on held-out synthetic ground truth):**

| Policy | Targeted | Spend | Realised net margin | Tenure lift (targeted) | Tenure lift (portfolio) |
|---|---|---|---|---|---|
| Survival margin-guarded | 1,432 | $21,210 | $24,454 | 18.1% | 1.59% |
| Naive binary churn | 2,695 | $48,510 | $8,800 | 22.5% | 3.02% |

Promo spend saved vs naive: **56.3%**. These are simulation results against the generator's known hazards and assumed offer effects, not production evidence.

![benchmark](outputs/plots/model_benchmark.png)
![frontier](outputs/plots/uplift_frontier.png)

**Swagger UI**  
![Swagger UI](outputs/screenshots/swagger_apidocs.png)

**Tab 1 - Overview & Methodology**  
![Tab 1 - Overview & Methodology](outputs/screenshots/tab1_overview.png)

**Tab 2 - Cohort Exploration**  
![Tab 2 - Cohort Exploration](outputs/screenshots/tab2_cohort.png)

**Tab 3 - Model Benchmark**  
![Tab 3 - Model Benchmark](outputs/screenshots/tab3_benchmark.png)

**Tab 4 - Simulator & Concierge**  
![Tab 4 - Simulator & Concierge](outputs/screenshots/tab4_simulator.png)

**Tab 5 - Policy Optimizer**  
![Tab 5 - Policy Optimizer](outputs/screenshots/tab5_policy.png)

**Tab 6 - End-to-End Flow (hotel example: PROACTIVE_SAVE)**  
![Tab 6 - End-to-End Flow (hotel example: PROACTIVE_SAVE)](outputs/screenshots/tab6_flow_hotel.png)

**Tab 6 - End-to-End Flow (retail example)**  
![Tab 6 - End-to-End Flow (retail example)](outputs/screenshots/tab6_flow_retail.png)

**Tab 6 - End-to-End Flow (hotel example: LOST_CAUSE)**  
![Tab 6 - End-to-End Flow (hotel example: LOST_CAUSE)](outputs/screenshots/tab6_flow_hotel_lost_cause.png)

<!-- BENCHMARK:END -->
