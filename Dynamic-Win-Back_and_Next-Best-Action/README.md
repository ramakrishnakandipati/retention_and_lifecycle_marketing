# Dynamic Win-Back & Next-Best-Action (NBA) Orchestration

GPU-accelerated multi-channel win-back for **dormant customers (9+ months inactive)**. For every decision the system chooses one arm of
**Channel × Offer Tier × Creative Theme × Send Window** (3 × 5 × 4 × 3 = 180 touch arms) **or the persistent No-Touch Holdout** (181 arms in total).
It maximises a margin- and fatigue-adjusted net reward while a deterministic guardrail layer enforces frequency caps, quiet hours, channel opt-ins,
a fatigue limit and a contribution-margin floor. A local `qwen3-vl-30b-a3b-instruct` model writes the creative and explains each decision.

> **Everything below was measured by `python scripts/run_e2e.py` on one RTX 3090 against a *synthetic* simulator with a hidden ground truth.**
> The numbers show that the machinery works and how the policies compare in that world; they are not a forecast for a real customer base.
> Tables marked *generated* are rewritten from `outputs/metrics/` by `python scripts/build_readme_flow.py`, so they always match the latest run.

## Contents

1. [Headline results](#headline-results)
2. [Quick start](#quick-start)
3. [The problem and the action space](#the-problem-and-the-action-space)
4. [Architecture](#architecture)
5. [End-to-end flow, stage by stage](#end-to-end-flow-stage-by-stage)
6. [Results and model comparison](#results-and-model-comparison)
7. [Mathematics](#mathematics)
8. [API](#api) and [Streamlit workbench](#streamlit-workbench)
9. [Repository layout and `outputs/` guide](#repository-layout)
10. [Design notes and limitations](#design-notes-and-limitations)
11. [Documentation map](#documentation-map)

---

## Headline results

<!-- HEADLINE:START -->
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
<!-- HEADLINE:END -->

## Quick start

```bash
pip install -r requirements.txt
playwright install chromium            # only for screenshots / the browser test
cp .env.example .env                   # optional: OPENAI_BASE_URL, LLM_MODEL, ports

python scripts/run_e2e.py              # ~3.5 min on an RTX 3090: data -> train -> OPE -> plots -> latency -> LLM demo
python api/app.py                      # http://127.0.0.1:5057/apidocs
streamlit run ui/streamlit_app.py      # http://localhost:8501
python scripts/capture_screenshots.py  # 7 screenshots into outputs/screenshots/
python scripts/build_readme_flow.py    # regenerate the generated README blocks from outputs/metrics
python presentation/build_deck.py      # rebuild the 65-slide deck
pytest -q                              # 45 tests (unit, API, outputs validity, headless-browser)
```

The local LLM is optional: with the server offline every LLM feature falls back to a deterministic template (logged with `fallback: true`).
A 30B model loaded in LM Studio occupies most of a 24 GB card, so `run_e2e.py` runs the GPU-heavy training *before* the first LLM call.

## The problem and the action space

A win-back programme has to decide, for each lapsed customer, **whether to contact them at all, and if so how**. Contacting too much costs margin
(discounts), burns goodwill (fatigue) and triggers opt-outs, which permanently lose the customer. The system therefore treats win-back as a
constrained decision problem rather than a mass mailing.

| Dimension | Values | Count |
|---|---|---|
| Channel | email, SMS, push (each with its own cost, opt-in and weekly cap: 4 / 2 / 3) | 3 |
| Offer tier | none, 5%, 10%, 20%, 30% off | 5 |
| Creative theme | content, social proof, urgency, nostalgia | 4 |
| Send window | morning, afternoon, evening | 3 |
| **Touch arms** | 3 × 5 × 4 × 3 | **180** |
| No-Touch Holdout (arm 0, always allowed) | the organic-reactivation baseline | +1 = **181** |

**Objective.** Maximise the expected *net reward* per customer: margin earned on a conversion, minus offer and channel cost, minus the expected
lifetime value lost on an opt-out, plus a small credit for engagement (formula in [Mathematics](#mathematics)).

## Architecture

### System overview

```mermaid
flowchart LR
  subgraph OFFLINE["Offline: data and training (scripts/run_e2e.py)"]
    SIM["Synthetic simulator<br/>50k dormant users x 14 days<br/>hidden ground truth"] --> LOG[("Logged decisions<br/>context, arm, propensity, reward")]
    LOG --> FE["Feature engineering<br/>phi(x, a), 92 dimensions"]
    FE --> LTS["Linear-TS"]
    FE --> NTS["Neural-TS"]
    FE --> CQL["Offline CQL"]
    FE --> XGB["GPU XGBoost<br/>mu_hat, pi0_hat, conversion, opt-out"]
    LTS & NTS & CQL & XGB --> MOD[("outputs/models")]
    LOG & XGB & MOD --> OPE["OPE: IPS, SNIPS, DM, DR<br/>+ bootstrap CIs"]
    MOD --> ROLL["Closed-loop 14-day rollouts<br/>+ online regret"]
  end
  subgraph ONLINE["Online: decision service (api/app.py)"]
    REQ["Customer context"] --> CTX["Feature engineering"]
    CTX --> MASK["Action masking layer<br/>allowed set A_t + reasons"]
    MASK --> POL["Policy: posterior sample or Q-argmax<br/>over A_t"]
    POL --> PROP["Epsilon floor + propensity clip"]
    PROP --> OUT["Arm, masked reasons,<br/>propensity, latency"]
    OUT --> LLM["Qwen3-VL<br/>copy and explanation"]
    OUT -.->|"delayed reward"| FB["/feedback<br/>rank-1 posterior update"]
  end
  MOD --> POL
  FB -.->|"checkpoint"| MOD
  OPE & ROLL --> UI["Streamlit workbench<br/>6 tabs + outputs gallery"]
  OUT --> UI
```

### Components

| Layer | Module | Responsibility |
|---|---|---|
| Configuration | `configs/config.yaml`, `src/utils/config.py` | action space, guardrail limits, reward constants, hyper-parameters, LLM settings |
| Data | `src/data/action_space.py`, `synthetic_generator.py`, `feature_engineering.py` | 181-arm registry and arm encoding, hidden-truth simulator, context features and φ(x, a) |
| Guardrails | `src/guardrails/action_masking.py` | vectorised allowed set A_t and a reason bitmask per arm |
| Models | `src/models/linear_thompson_gpu.py`, `neural_thompson_gpu.py`, `offline_cql_gpu.py`, `reward_propensity_gpu.py` | Linear-TS / LinUCB, Neural-TS, CQL, XGBoost nuisance models |
| Evaluation | `src/evaluation/ope_estimators.py`, `plots.py`, `feature_visualizer.py` | IPS / SNIPS / DM / DR with clustered bootstrap, 300-DPI plots, EDA and SHAP charts |
| Pipeline | `src/pipeline/train_pipeline.py`, `inference_engine.py`, `policies.py` | train and evaluate everything, serve one decision, wrap policies behind one interface |
| Serving | `api/app.py` | Flask + flasgger endpoints, Pydantic validation, JSON audit log |
| UI | `ui/streamlit_app.py`, `ui/flow_tab.py` | six-tab workbench; tab 6 renders `end_to_end_flow.json` |
| Reporting | `src/flow_report.py`, `scripts/build_readme_flow.py`, `presentation/` | per-stage metrics and examples, generated README blocks, 65-slide deck |
| Artifacts | `src/utils/output_manager.py` | creates, indexes (`outputs/manifest.json`) and validates the `outputs/` tree |

### How the pieces work together, in steps

1. **Simulate and log.** The simulator draws 50,000 dormant customers and runs a stochastic rule-based *logging policy* for up to 14 days. Every decision is stored with its true propensity, so later importance weighting is exact.
2. **Represent.** Context is engineered into 19 signals; each arm gets a 16-dimensional encoding; φ(x, a) joins them with a channel interaction block into 92 numbers.
3. **Train.** Linear-TS, Neural-TS and CQL train on the logs (GPU); XGBoost learns the reward baseline and the logging propensity that OPE needs.
4. **Evaluate offline.** OPE estimates each policy's value from the logs with intervals; closed-loop rollouts measure the real 14-day outcome in the simulator.
5. **Serve.** For one customer the engine masks illegal arms, samples from the posterior, picks the best allowed arm, estimates the propensity and returns everything inside 25 ms.
6. **Explain.** The optional LLM turns the decision and its guardrail facts into copy and a plain-language diagnostic; without the server a template is used.
7. **Learn.** A delayed outcome arrives at `/feedback`, becomes a reward, and updates the posterior with a rank-1 update that is checkpointed to disk.

### Decision service request flow

```mermaid
sequenceDiagram
  autonumber
  participant C as Client / Streamlit
  participant A as Flask API
  participant E as Inference engine
  participant G as Masking layer
  participant P as Policy (GPU)
  participant L as Qwen3-VL (optional)
  C->>A: POST /api/v1/decide
  A->>A: validate (Pydantic), 422 on error
  A->>E: context tensor
  E->>G: evaluate 5 rules for 180 arms
  G-->>E: allowed set A_t + reasons
  E->>P: sample theta or argmax Q over A_t
  P-->>E: arm + propensity (32 draws, epsilon floor, clip 0.01)
  E-->>A: decision + latency_ms + sla_ok
  A-->>C: JSON
  opt include_copy or include_explanation
    A->>L: facts + chosen arm
    L-->>A: creative + diagnostic (or template fallback)
  end
  Note over A: every call appended to api_requests.jsonl
```

### Guardrail layer

```mermaid
flowchart TD
  X["Context x"] --> A1["Opt-in: channel consent"]
  X --> A2["Frequency cap: 7-day touches per channel"]
  X --> A3["Quiet hours: window overlaps or already ended"]
  X --> A4["Margin floor: order margin after discount at least tau"]
  X --> A5["Fatigue: unopened streak below limit"]
  A1 & A2 & A3 & A4 & A5 --> AND["AND over arms<br/>boolean tensor 180"]
  AND --> SET["A_t = allowed arms + No-Touch Holdout"]
  SET --> POL["Every policy chooses inside A_t only"]
  POL --> ZERO["Violation probability is exactly 0"]
```

The holdout is always a member of `A_t`, so a policy can never be forced into a violating touch; the layer also returns *why* each arm was blocked.

### Model architectures

```mermaid
flowchart LR
  subgraph LT["Linear-TS"]
    P1["phi(x,a) 92-d"] --> P2["Posterior B = lambda I + sum phi phi^T<br/>theta_hat = B^-1 b"]
    P2 --> P3["Cholesky B = L L^T<br/>theta_tilde = theta_hat + v L^-T xi"]
    P3 --> P4["score = phi . theta_tilde<br/>argmax over A_t"]
  end
  subgraph NT["Neural-TS"]
    N1["x, z_a"] --> N2["Residual MLP backbone<br/>bf16 AMP, MSE + L2"]
    N2 --> N3["65-d penultimate features h"]
    N3 --> N4["Exact Bayesian linear last layer<br/>sample weights, score = h . w"]
  end
  subgraph QL["Offline CQL"]
    Q1["State: context + fatigue"] --> Q2["Q-network, target network"]
    Q2 --> Q3["Loss: Bellman error<br/>+ alpha (masked logsumexp Q - Q of logged arm)"]
    Q3 --> Q4["argmax Q over A_t"]
  end
```

| Model | Why it is in the repository |
|---|---|
| Linear-TS | fast, interpretable baseline with exact uncertainty; the default policy and a safe fallback |
| LinUCB | the optimistic counterpart of Thompson sampling, used in the online-regret comparison |
| Neural-TS | captures non-linear arm-context interactions while keeping a tractable posterior over the last layer |
| Offline CQL | plans over a 14-day journey and stays inside the logged data's support through the conservative penalty |
| GPU XGBoost | reward model for DM / DR, propensity model, conversion and opt-out diagnostics |
| Baselines | Batch-and-Blast, Rule-Based Heuristic, Random (guardrailed), No-Touch, and a Myopic Oracle upper bound |

## End-to-end flow, stage by stage

The system has nine stages. Each stage below has a **flow diagram**, numbered **steps**, **stage metrics** and **worked examples** taken from three
traced customers (A: lapsed hospitality VIP, B: fatigued e-commerce bargain shopper, C: long-dormant SMS-first shopper). *Generated.*

```mermaid
flowchart LR
  S1["1 Data"] --> S2["2 Features"] --> S3["3 Masking"] --> S4["4 Training"] --> S5["5 Decision"]
  S5 --> S6["6 LLM copy"]
  S5 --> S7["7 Feedback"]
  S4 --> S8["8 OPE"]
  S4 --> S9["9 Rollouts"]
  S7 -.-> S4
```

<!-- FLOW:START -->
#### Overall 14-day closed-loop KPIs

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


#### Worked customers (traced through every customer-level stage)

| id | archetype | industry | days dormant | LTV | margin | touches 7d | unopened | local hour | preferred channel |
|---|---|---|---|---|---|---|---|---|---|
| A | Lapsed hospitality VIP | hospitality | 420 | 1800 | 42% | 0 | 0 | 9 | email |
| B | Fatigued e-commerce bargain shopper | ecommerce | 330 | 260 | 30% | 3 | 5 | 15 | push |
| C | Long-dormant SMS-first shopper | ecommerce | 560 | 420 | 36% | 1 | 2 | 8 | sms |


### Stage 1 · Synthetic dormant-customer data & logging policy

A vectorised GPU simulator generates 14-day win-back trajectories for 9+ month dormant customers (e-commerce and hospitality) with seasonality, fatigue decay, price elasticity and opt-outs. A stochastic heuristic *logging policy* acts under the same guardrails and stores its true propensity.

**Why this stage exists.** Create a realistic, fully observed world in which the true value of every action is known, so that every later estimate can be checked against the truth.

**Flow diagram**

```mermaid
flowchart LR
  A["50,000 dormant users<br/>9+ months inactive"] --> B["Hidden response model<br/>seasonality, fatigue, price elasticity,<br/>channel / theme / window effects"]
  B --> C["Logging policy<br/>stochastic rule-based, epsilon 0.1<br/>runs under the same guardrails"]
  C --> D[("Logged decisions<br/>context, arm, propensity,<br/>outcome, reward")]
  D --> E["User-level split<br/>train 30k / val 5k / test 15k"]
```

**Steps**

1. Draw each customer's profile: industry, days dormant, lifetime value, margin, preferred channel, opt-ins, seasonal peak.
2. For up to 14 days the logging policy picks an arm among the allowed ones, or the No-Touch holdout, and stores the **true propensity** of that choice.
3. The hidden simulator turns the touch into a click, a conversion or an opt-out; fatigue state and the unopened streak update after every touch.
4. Reward is computed with the specification formula and stored next to the context, arm and propensity.
5. Users (not rows) are split into train / validation / test so that one customer never appears on both sides.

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

**Why this stage exists.** Turn raw context into the vector the models score, and give every arm a compact encoding so that 180 arms share statistical strength.

**Flow diagram**

```mermaid
flowchart LR
  A["Raw context<br/>dormancy, LTV, margin,<br/>touches, streak, hour, opt-ins"] --> B["Engineered signals x<br/>19 features: log LTV, recency decay,<br/>season closeness, cyclical hour"]
  C["Arm a<br/>channel, offer, theme, window"] --> D["Arm encoding z_a<br/>16 dimensions"]
  B --> E["phi(x, a)<br/>x, z_a, vec of x with z_channel"]
  D --> E
  E --> F["92-dimensional vector<br/>19 + 16 + 57"]
```

**Steps**

1. Normalise and transform the raw fields (log of LTV and dormancy, sine and cosine of the local hour, closeness to the seasonal peak, rolling touch counter).
2. Look up the arm in the 181-entry registry and build its encoding: one-hot channel, offer depth, theme and window, plus cost features.
3. Concatenate context, arm encoding and the outer product of the context with the channel encoding (19 × 3 = 57 interaction terms).
4. The fitted preprocessor is saved (`feature_preprocessor.joblib`) so training and serving use identical transforms.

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

**Why this stage exists.** Make rule violations impossible by construction: arms that break a rule never reach the policy.

**Flow diagram**

```mermaid
flowchart TD
  X["Context x"] --> R1{"Opt-in<br/>for the channel?"}
  X --> R2{"Frequency cap<br/>7-day window?"}
  X --> R3{"Quiet hours or<br/>window already passed?"}
  X --> R4{"Margin floor<br/>margin after discount >= tau?"}
  X --> R5{"Unopened streak<br/>below the fatigue limit?"}
  R1 & R2 & R3 & R4 & R5 --> AND["Allowed set A_t<br/>boolean mask over 180 touch arms<br/>plus reason bitmask per arm"]
  H(["No-Touch holdout"]) -->|"always allowed"| AND
  AND --> P["Policy chooses only inside A_t"]
```

**Steps**

1. Each of the five rules is evaluated for **all 180 arms at once** as a boolean tensor on the GPU.
2. The rules are combined with AND; a bitmask records which rules removed each arm, so every refusal can be explained.
3. The holdout arm is always appended, so the allowed set is never empty (53% of contexts allow only the holdout).
4. Because the policy only ever sees `A_t`, the probability of choosing a violating arm is exactly zero, for every policy.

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

**Why this stage exists.** Fit the three decision policies and the four XGBoost nuisance models that OPE and the reward baseline need.

**Flow diagram**

```mermaid
flowchart LR
  D[("Train split<br/>350,619 decisions")] --> L["Linear-TS<br/>ridge posterior B, theta_hat<br/>one pass, Cholesky"]
  D --> N["Neural-TS<br/>residual net, bf16 AMP,<br/>then exact Bayesian last layer"]
  D --> C["CQL<br/>14-step episodes, masked<br/>log-sum-exp penalty"]
  D --> X["GPU XGBoost<br/>reward mu_hat, propensity pi0_hat,<br/>conversion, opt-out"]
  L & N & C & X --> S[("outputs/models<br/>.pt, .json, .joblib")]
  S --> V["Validation metrics<br/>training_summary.json"]
```

**Steps**

1. **Linear-TS**: accumulate B = λI + ΣφφT and b = Σφ·R in a single GPU pass, then solve for the posterior mean with a Cholesky factor.
2. **Neural-TS**: train a residual MLP with mean-squared error and an L2 term for 8 epochs under bf16 autocast; then freeze it and fit an exact Bayesian linear layer on the 65 penultimate features.
3. **CQL**: build 14-step episodes from the logs, train a Q-network and a target network for 30 epochs with the conservative penalty restricted to the allowed arms.
4. **XGBoost** (`device="cuda"`): reward model μ̂(x,a) for DM/DR, propensity model π̂₀(a|x), and conversion / opt-out classifiers for diagnostics.
5. Record validation metrics and the peak GPU memory, and save every model into `outputs/models/`.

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

**Why this stage exists.** Answer one customer request inside the 25 ms budget: mask, sample, return the arm with its propensity and an explanation.

**Flow diagram**

```mermaid
sequenceDiagram
  participant C as Client
  participant API as Flask /api/v1/decide
  participant E as Inference engine
  participant G as Masking layer
  participant P as Policy on GPU
  participant LLM as Qwen3-VL optional
  C->>API: customer context
  API->>E: validated context tensor
  E->>G: mask all 180 arms
  G-->>E: allowed set A_t + reasons
  E->>P: one posterior draw, argmax over A_t
  P-->>E: arm, 32-draw propensity, expected reward
  E-->>API: arm, masked arms, propensity, latency, sla_ok
  API-->>C: JSON response
  API-->>LLM: copy and diagnostics, off the critical path
```

**Steps**

1. Validate the request (Pydantic) and build the context tensor; `days_dormant`, `historical_ltv`, `gross_margin_rate` are required, anything invalid returns HTTP 422.
2. Run the masking layer to get `A_t` and the reasons for every blocked arm.
3. Draw **one** posterior sample (Linear/Neural-TS) or take the Q-argmax (CQL) and pick the best arm inside `A_t`; with probability ε explore uniformly inside `A_t`.
4. Estimate the propensity with 32 Monte-Carlo draws, add the ε-floor and clip it below at 0.01 so later importance weights stay bounded.
5. Return the arm, masked arms with reasons, propensity, expected net reward, `latency_ms` and an `sla_ok` flag; copy and explanation are optional.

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

**Why this stage exists.** Give the chosen arm a voice and give the decision an explanation, using only facts the engine already computed.

**Flow diagram**

```mermaid
flowchart LR
  A["Chosen arm + customer context"] --> B["Persona enrichment prompt"]
  B --> C["Creative prompt<br/>subject and body in the arm's theme"]
  A --> D["Diagnostic prompt<br/>guardrail facts + runner-up arms"]
  C & D --> E{"LM Studio reachable?"}
  E -->|"yes"| F["qwen3-vl-30b-a3b-instruct"]
  E -->|"no"| G["Deterministic template<br/>logged with fallback true"]
  F & G --> H[("llm_generation.jsonl")]
```

**Steps**

1. Build three prompts: persona enrichment, creative copy in the chosen theme, and a decision diagnostic.
2. The diagnostic prompt receives only pre-computed facts (masked rules, scores, propensity), so the model explains the decision rather than inventing one.
3. Call the local Qwen3-VL through the OpenAI-compatible endpoint with a short timeout and a health probe.
4. On any failure fall back to a template, and log every call (including the fallback flag and latency) to `llm_generation.jsonl`.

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

**Why this stage exists.** Learn from the outcome of each decision without retraining: a delayed reward becomes a rank-1 posterior update.

**Flow diagram**

```mermaid
flowchart LR
  A["Outcome arrives later<br/>convert, click, opt-out, margin"] --> B["Reward R_t<br/>specification formula"]
  B --> C["Cached decision<br/>phi(x, a) of the served arm"]
  C --> D["Rank-1 update<br/>B = B + phi phi^T, b = b + phi R"]
  D --> E["Refresh Cholesky and posterior mean"]
  E --> F[("Checkpoint<br/>outputs/models/*.pt")]
  D --> G["Neural-TS last layer<br/>same update on penultimate features"]
```

**Steps**

1. `POST /api/v1/feedback` receives the outcome; the user's cached decision (or an explicit context) supplies φ(x, a).
2. Compute R_t with λ_unsub = 0.15, γ_engage = 0.5 and pLTV = 0.5 · LTV: an opt-out costs the expected lifetime value, a click without a conversion earns a small credit.
3. Apply B ← B + φφᵀ and b ← b + φR under a lock, refresh the Cholesky factor and posterior mean on the GPU, and update the Neural-TS last layer the same way.
4. Checkpoint to `outputs/models/`, so the next process starts from the updated posterior.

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

**Why this stage exists.** Estimate how a new policy would have performed on the logs, with uncertainty, before it ever touches a customer.

**Flow diagram**

```mermaid
flowchart TD
  A[("60,000 held-out decisions<br/>with logged propensities")] --> B["Target policy probabilities pi_e(a given x)"]
  B --> W["Clipped weights w = min(20, pi_e / pi_0)"]
  A --> W
  A --> MU["XGBoost reward model mu_hat"]
  W --> I["IPS and SNIPS"]
  MU --> DM["Direct method"]
  W & MU --> DR["Doubly robust"]
  I & DM & DR --> BS["User-clustered bootstrap<br/>1,000 resamples"]
  BS --> T["Estimate, 95% CI,<br/>effective sample size, simulator truth"]
```

**Steps**

1. Compute the target policy's action probabilities for every logged context, restricted to the allowed set.
2. Form the importance weight w = min(c_max, π_e / π₀) with c_max = 20.
3. IPS and SNIPS re-weight the observed rewards; DM averages the reward model over the target policy's choices; DR adds a weighted residual correction to DM.
4. Resample **users** (not rows) 1,000 times to get intervals that respect within-user correlation.
5. Compare each estimate with the simulator-truth value, which only a synthetic world can provide.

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

**Why this stage exists.** Measure what really happens when a policy acts for 14 days and each touch changes the customer's fatigue.

**Flow diagram**

```mermaid
flowchart LR
  A["6,000 simulated customers<br/>common random numbers"] --> B["Day t: policy sees state and mask"]
  B --> C["Chooses arm or holdout"]
  C --> D["Hidden simulator<br/>click, convert, opt-out"]
  D --> E["Fatigue and streak update"]
  E -->|"next day, until day 14"| B
  D --> F["Net reward, conversion,<br/>opt-out, touches, incentive cost"]
  F --> G["policy_kpi_comparison.csv"]
```

**Steps**

1. Create the same 6,000 customers for every policy and reuse the same random draws (common random numbers) so differences are not simulation noise.
2. Each day the policy sees the current state and the allowed set, then chooses an arm or the holdout.
3. The simulator reveals the outcome and updates fatigue and the unopened streak, which changes tomorrow's response and tomorrow's mask.
4. After 14 days aggregate conversion, net reward, margin, incentive cost, opt-out and touches per customer, with standard errors.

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

## Results and model comparison

*Generated from `outputs/metrics/`.*

<!-- RESULTS:START -->
### 1. Closed-loop 14-day KPIs (`policy_kpi_comparison.csv`, 6,000 customers, common random numbers)

| Policy | Conversion | Net reward / user (± SE) | Net margin / user | Incentive cost / user | Opt-out | Touches / user | Conv. vs blast | Opt-out vs blast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No-Touch (Holdout only) | 3.2% | 1.56 ± 0.14 | 1.56 | 0.00 | 0.0% | 0.00 | -85.5% | -100% |
| Batch-and-Blast | 22.5% | -6.65 ± 0.48 | 4.96 | 6.35 | 22.4% | 5.76 | +0.0% | +0% |
| Rule-Based Heuristic | 19.5% | 2.54 ± 0.22 | 3.85 | 6.14 | 2.7% | 1.50 | -13.2% | -88% |
| Linear-TS (GPU) | 20.8% | 4.60 ± 0.32 | 7.20 | 2.72 | 6.0% | 3.65 | -7.2% | -73% |
| Neural-TS (GPU) | 24.6% | 3.60 ± 0.34 | 7.18 | 4.44 | 7.9% | 3.76 | +9.5% | -65% |
| Offline CQL (GPU) | 22.4% | 2.93 ± 0.29 | 5.21 | 6.14 | 4.3% | 2.12 | -0.4% | -81% |
| Random (guardrailed) | 18.4% | 0.75 ± 0.34 | 5.36 | 3.55 | 9.4% | 4.16 | -18.1% | -58% |
| Myopic Oracle (upper bound) | 33.3% | 7.86 ± 0.32 | 10.10 | 5.88 | 5.7% | 3.52 | +48.3% | -75% |

How to read it, relative to Batch-and-Blast and the brief's targets (conversion lift +10 to +20%, opt-out reduction about 30%):

* **Opt-out: -73% (Linear-TS), -65% (Neural-TS), -81% (CQL).** The −30% target is met by every learned policy, mainly because blasting ignores caps and fatigue.
* **Conversion: Neural-TS +9.5%** (just under the +10% bottom of the target range), Linear-TS -7.2%, CQL -0.4%. Against the rule-based heuristic the learned policies reach +7% (Linear-TS), +26% (Neural-TS) and +15% (CQL). The learned policies win mostly on **net reward**: blasting converts about as many customers but loses 22% of them.
* **Net reward:** best learned policy is Linear-TS (GPU) at 4.60 per customer, against -6.65 for blasting and 2.54 for the heuristic; it captures 59% of the oracle's 7.86.
* **The holdout is a strong baseline** (1.56): in this world most touches do not repay their opt-out risk, which is exactly what the No-Touch arm and the guardrails are for.
* Rewards are sparse (about 1% of decisions convert), which limits how much of the oracle any learner can recover from 30,000 training users.

### 2. Model comparison

#### 2.1 What each model is

| Model | Type | Learns from | Uncertainty | Sequence aware | Fit time | Parameters |
|---|---|---|---|---|---|---|
| Rule-Based Heuristic | hand-written rules | nothing | none | no | none | none |
| Random (guardrailed) | uniform over A_t | nothing | none | no | none | none |
| Linear-TS | contextual bandit, Bayesian ridge | logged one-step rewards | exact Gaussian posterior over 92 weights | no | 0.22 s | 92 |
| LinUCB | contextual bandit | online rewards | upper confidence bound | no | online only | 92 |
| Neural-TS | deep features + Bayesian last layer | logged one-step rewards | exact posterior over 65 last-layer weights | no | 13.7 s | 79,745 |
| Offline CQL | offline reinforcement learning | 14-step logged episodes | conservative Q-values | yes (γ = 0.9) | 57.9 s | Q-network |
| Myopic oracle | upper bound | simulator truth | n/a | no | n/a | n/a |

#### 2.2 How they behave

| Model | Conversion | Net reward / user | % of oracle | Opt-out | Touches / user | Guardrail violations |
|---|---:|---:|---:|---:|---:|---:|
| Batch-and-Blast | 22.5% | -6.65 | -85% | 22.4% | 5.76 | 47.6% |
| Rule-Based Heuristic | 19.5% | 2.54 | 32% | 2.7% | 1.50 | 0.0% |
| Linear-TS | 20.8% | 4.60 | 59% | 6.0% | 3.65 | 0.0% |
| Neural-TS | 24.6% | 3.60 | 46% | 7.9% | 3.76 | 0.0% |
| Offline CQL | 22.4% | 2.93 | 37% | 4.3% | 2.12 | 0.0% |
| Myopic oracle | 33.3% | 7.86 | 100% | 5.7% | 3.52 | 0.0% (masked) |

**Linear-TS** is the profit leader (4.60). It picks few, well-chosen touches (3.65 per customer), cuts incentive cost to 2.72 and keeps opt-out at 6.0%. It fits in 0.22 s, is fully interpretable and is the safest default. Its validation R² is only 0.013: sparse rewards leave little signal, yet that small signal is enough to rank arms.

**Neural-TS** has the best conversion (24.6%, +9.5% vs blast) because the residual features capture non-linear arm-context interactions that the linear model cannot. It converts more but touches and discounts more, so its net reward (3.60) trails Linear-TS. The reward network overfits quickly (validation MSE 0.990 against train 0.957), which is why training stops at 8 epochs. Use it where conversion volume matters and keep a holdout to check it.

**Offline CQL** is the most conservative sequential policy: fewest touches (2.12) and the lowest opt-out of the three (4.3%). It reasons over 14 days, so it can spend a content touch first and an incentive later. Its Q-values are discounted multi-day returns (mean Q 1.23), so they are not comparable with one-step estimates; evaluate it by rollout, not by one-step OPE.

**Why not blast?** Batch-and-Blast converts 22.5% but loses 22.4% of customers and 6.65 per customer after opt-out costs, and 47.6% of its decisions break a rule.

#### 2.3 Comparison across the flow

| Stage | Measure | Linear-TS | Neural-TS | CQL |
|---|---|---|---|---|
| 4 Training | fit time | 0.22 s | 13.7 s | 57.9 s |
| 4 Training | validation signal | R² 0.013 | MSE 0.990 (scaled) | Bellman 0.562 |
| 5 Decision | GPU P50 / P95 / P99 ms | 2.3 / 2.8 / 3.2 | 5.6 / 6.5 / 7.9 | 2.2 / 2.7 / 3.0 |
| 5 Decision | CPU P50 / P95 / P99 ms | 1.2 / 2.9 / 4.5 | 2.8 / 7.5 / 13.4 | 0.9 / 1.2 / 2.2 |
| 3 Masking | guardrail violations | 0.0% | 0.0% | 0.0% |
| 8 OPE | DR estimate (truth) | 0.518 (0.526) | 0.517 (0.409) | 0.283 (0.230) |
| 8 OPE | effective sample size | 10,970 | 9,663 | 17,791 |
| 9 Rollout | net reward / user | 4.60 | 3.60 | 2.93 |
| 9 Rollout | conversion | 20.8% | 24.6% | 22.4% |
| 9 Rollout | opt-out | 6.0% | 7.9% | 4.3% |

#### 2.4 Which model for which job

| Need | Choose | Because |
|---|---|---|
| Default production policy, interpretable, instant retrain | Linear-TS | highest net reward, 0.2 s fit, exact posterior, safe fallback |
| Maximum conversions where volume matters | Neural-TS | highest conversion; monitor opt-out and keep a holdout |
| Low-pressure, sequenced journeys | Offline CQL | fewest touches, lowest opt-out; evaluate by rollout |
| Cold start with no logs | LinUCB or Linear-TS (online) | learn from feedback with the rank-1 update |
| Any of the above | keep the masking layer | violations are 0.0% only because of the mask |

### 3. Off-policy evaluation (`ope_evaluation_summary.json`, 60,000 held-out decisions, user-clustered bootstrap)

Per-decision expected net reward; the last two columns are the simulator ground truth and the doubly-robust error.

| Policy | IPS | SNIPS | DM | DR [95% CI] | Truth | DR − truth | ESS | Clipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logging policy (pi_0) | 0.127 | 0.127 | 0.201 | **0.128** [0.065, 0.188] | 0.127 | +0.001 | 60,000 | 0.00% |
| Rule-Based Heuristic | 0.136 | 0.137 | 0.249 | **0.149** [0.112, 0.187] | 0.161 | -0.013 | 18,199 | 0.11% |
| Linear-TS (GPU) | 0.235 | 0.275 | 0.585 | **0.518** [0.388, 0.644] | 0.526 | -0.008 | 10,970 | 0.68% |
| Neural-TS (GPU) | 0.328 | 0.385 | 0.561 | **0.517** [0.312, 0.737] | 0.409 | +0.108 | 9,663 | 0.70% |
| Offline CQL (GPU) | 0.258 | 0.263 | 0.301 | **0.283** [0.168, 0.452] | 0.230 | +0.053 | 17,791 | 0.14% |
| Random (guardrailed) | 0.043 | 0.043 | 0.130 | **0.041** [-0.047, 0.123] | 0.042 | -0.001 | 47,138 | 0.00% |

* **DM is biased upwards** for every policy: the XGBoost reward model over-estimates arms that the logs barely cover.
* **IPS and SNIPS are unbiased but noisy** when the target policy concentrates probability mass; the effective sample size falls from 60,000 (the logging policy) to 9,663 for the most concentrated target.
* **DR combines both** and tracks the truth for the heuristic, Linear-TS and random policies (mean |error| over all policies 0.031), but **over-estimates Neural-TS (GPU) (+0.108)**; read its interval before trusting a point estimate.
* OPE ranks the policies correctly at the top and bottom and is a screening tool; it measures one-step value, so CQL's sequential benefit shows up only in the rollouts of section 1.

### 4. Guardrails (`guardrail_audit_stats.json`)

| Rule | Rejects (context × touch arm) |
|---|---:|
| Quiet hours / window already passed | 60.0% |
| Frequency cap | 43.0% |
| Channel opt-in | 33.9% |
| Fatigue streak | 19.2% |
| Margin floor | 11.0% |

Overall 89.5% of context-arm pairs are blocked; on average 18.8 of 180 touch arms survive and 53% of contexts allow **only** the holdout. Selected-arm violation rate: learned policies **0.0%**, Batch-and-Blast 47.6%, and the heuristic without the masking layer 24.0% (margin floor 13.7%, quiet hours 12.5%, opt-in 9.2%).

### 5. Decision latency (`inference_latency_bench.json`, ms, single request, 300 calls per policy)

| Policy | GPU P50 | GPU P95 | GPU P99 | CPU P50 | CPU P95 | CPU P99 |
|---|---:|---:|---:|---:|---:|---:|
| Linear-TS | 2.3 | 2.8 | 3.2 | 1.2 | 2.9 | 4.5 |
| Neural-TS | 5.6 | 6.5 | 7.9 | 2.8 | 7.5 | 13.4 |
| CQL | 2.2 | 2.7 | 3.0 | 0.9 | 1.2 | 2.2 |

SLA 25 ms at P99 on GPU: **pass**. For a single customer the CPU is as fast or faster (kernel-launch and synchronisation overhead dominate); the GPU pays off for batch work such as training, 6,000-customer rollouts and 60,000 × 181 OPE matrices. Percentiles move when other processes share the GPU: one earlier run measured Neural-TS P99 at 49 ms under contention and under 10 ms alone.

### 6. Online learning speed (cumulative regret after 30,000 rounds, lower is better)

| Policy | Cumulative regret |
|---|---:|
| Neural-TS (warm backbone) | 16,719 |
| LinUCB (cold start) | 16,947 |
| Linear-TS (cold start) | 18,925 |
| Rule-Based Heuristic | 20,531 |
| Random (guardrailed) | 24,259 |

Neural-TS with a warm backbone learns fastest, LinUCB is close, cold-start Linear-TS is better than the heuristic but not by much, and every curve is still close to linear: with a conversion probability near 1% per decision, online learning is slow. This is why offline pre-training on logs matters.

### 7. Training summary (`training_summary.json`)

| Model | Setting | Result |
|---|---|---|
| Linear-TS | d = 92, ridge λ 1.0, v 0.6 | 350,619 rows in 0.22 s; val R² 0.013 |
| Neural-TS | 8 epochs, 79,745 parameters, bf16 AMP | 13.7 s; train MSE 0.957, val MSE 0.990 |
| CQL | 30 epochs, γ 0.9, α 1.0 | 57.9 s; Bellman 0.562, conservative 1.466 |
| XGBoost (CUDA) | reward, propensity, conversion, opt-out | 27.3 s; reward R² -0.032, conversion AUC 0.874, opt-out AUC 0.642, propensity NLL 1.444 vs 1.413 |
| Total | NVIDIA GeForce RTX 3090 | 101 s; peak VRAM 460 MB |

The reward model has no explanatory power in the regression sense (R² near zero) because a conversion happens in only about 2% of decisions, yet conversion AUC is high: the signal is in *ranking* arms, not in predicting dollar values. That is why policies are judged by OPE and rollouts rather than R².

### 8. Plots

| | |
|---|---|
| ![Regret](outputs/plots/cumulative_regret_curves.png) | ![OPE](outputs/plots/ope_policy_comparison_ci.png) |
| ![Pareto](outputs/plots/uplift_vs_optout_pareto.png) | ![Calibration](outputs/plots/calibration_reliability.png) |
| ![Neural loss](outputs/plots/neural_ts_training_loss.png) | ![CQL loss](outputs/plots/cql_bellman_conservative_loss.png) |
<!-- RESULTS:END -->

## Mathematics

Summary of the seven formula groups; the full derivations are in [`MATHEMATICAL_FORMULATION.md`](MATHEMATICAL_FORMULATION.md).

**1. Factored representation** ($d = 19 + 16 + 57 = 92$; arm $a=0$ is the holdout)

```math
\phi(\mathbf{x}_t, a) = \left[\, \mathbf{x}_t \;\middle|\; \mathbf{z}_a \;\middle|\; \operatorname{vec}\!\big(\mathbf{x}_t \otimes \mathbf{z}_{\mathrm{channel}(a)}\big) \,\right] \in \mathbb{R}^{92}
```

**2. Net reward** ($\lambda_{\mathrm{unsub}} = 0.15$, $\gamma_{\mathrm{engage}} = 0.5$, $\widehat{\mathrm{pLTV}} = 0.5 \cdot \mathrm{LTV}$)

```math
R_t = \mathbb{I}(\mathrm{Convert}_t)\,\big(M_t - C_{\mathrm{offer}}(a_t) - C_{\mathrm{channel}}(a_t)\big)
      - \lambda_{\mathrm{unsub}}\,\mathbb{I}(\mathrm{OptOut}_t)\,\widehat{\mathrm{pLTV}}_t
      + \gamma_{\mathrm{engage}}\,\mathbb{I}(\mathrm{Click}_t \wedge \neg\mathrm{Convert}_t)
```

**3. Guardrail masking**

```math
\mathcal{A}_t = \Big\{\, a \;:\; \mathrm{Cap}_a = 1 \,\wedge\, \mathrm{OptIn}_a = 1 \,\wedge\, \mathrm{QuietHrs}_a = 1 \,\wedge\, \mathrm{Fatigue}_a = 1 \,\wedge\, \mathbb{E}\big[M_t - C_{\mathrm{offer}}(a) \mid \mathbf{x}_t\big] \ge \tau_{\mathrm{margin}} \Big\} \cup \{a_{\mathrm{holdout}}\}
```

**4. Logged propensity with an $\epsilon$ floor** (clipped below at $0.01$)

```math
p(a_t \mid \mathbf{x}_t) = (1-\epsilon)\,\mathbb{P}_\pi\!\Big(a_t = \arg\max_{a \in \mathcal{A}_t} \tilde r_{t,a}\Big) + \frac{\epsilon}{|\mathcal{A}_t|}
```

**5. Linear Thompson sampling** (posterior update, mean, and one Cholesky solve per sample)

```math
\mathbf{B}_t = \lambda \mathbf{I} + \sum_{s<t} \phi_s \phi_s^{\top}, \qquad
\hat{\theta}_t = \mathbf{B}_t^{-1} \sum_{s<t} \phi_s R_s, \qquad
\tilde{\theta}_t = \hat{\theta}_t + v\,\mathbf{L}_t^{-\top} \boldsymbol{\xi}, \quad \mathbf{B}_t = \mathbf{L}_t \mathbf{L}_t^{\top}, \ \boldsymbol{\xi} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
```

**6. Neural Thompson sampling.** A backbone $h_\psi(\mathbf{x}, \mathbf{z}_a) \in \mathbb{R}^m$ feeds an exact Bayesian linear layer on $[h_\psi ; 1]$:

```math
\mathbf{B}_{\mathrm{last}} = \lambda \mathbf{I} + \sum_i \tilde h_i \tilde h_i^{\top}, \qquad
\tilde\theta_{\mathrm{last}} = \hat\theta_{\mathrm{last}} + v\,\hat\sigma\,\mathbf{L}_{\mathrm{last}}^{-\top}\boldsymbol{\xi}
```

**7. Conservative Q-learning** (log-sum-exp restricted to the allowed arms $\mathcal{A}(s)$)

```math
\min_{\theta}\; \alpha \Big( \mathbb{E}_{s}\Big[ \log \sum_{a \in \mathcal{A}(s)} e^{Q_\theta(s,a)} \Big] - \mathbb{E}_{(s,a)}\big[ Q_\theta(s,a) \big] \Big)
+ \frac{1}{2}\, \mathbb{E}\Big[ \big( Q_\theta(s,a) - \mathcal{B}^{\pi} Q_{\bar\theta}(s,a) \big)^{2} \Big]
```

**8. Off-policy evaluation** (clipped weights, SNIPS, doubly robust; $c_{\max} = 20$)

```math
w_i = \min\!\Big( c_{\max},\ \frac{\pi_e(a_i \mid \mathbf{x}_i)}{\pi_0(a_i \mid \mathbf{x}_i)} \Big), \qquad
\hat V_{\mathrm{SNIPS}} = \frac{\sum_i w_i R_i}{\sum_i w_i}
```

```math
\hat V_{\mathrm{DR}} = \frac{1}{N} \sum_{i=1}^{N} \Big[ \sum_{a} \pi_e(a \mid \mathbf{x}_i)\, \hat\mu(\mathbf{x}_i, a) + w_i \big( R_i - \hat\mu(\mathbf{x}_i, a_i) \big) \Big]
```

**9. Cumulative regret against the myopic oracle**

```math
\mathrm{Regret}(T) = \sum_{t=1}^{T} \Big[ r^{*}(\mathbf{x}_t, a_t^{*}) - r^{*}(\mathbf{x}_t, a_t) \Big]
```

| Symbol | Meaning |
|---|---|
| $\mathbf{x}_t$ | engineered customer context at decision $t$ (19 features) |
| $\mathbf{z}_a$ | 16-dimensional arm encoding (channel, offer, theme, window, holdout flag) |
| $M_t$, $C_{\mathrm{offer}}$, $C_{\mathrm{channel}}$ | order margin, discount cost, channel cost |
| $\widehat{\mathrm{pLTV}}$ | value lost if the customer opts out (0.5 × lifetime value) |
| $\mathcal{A}_t$ | allowed arm set after the guardrails |
| $\tau_{\mathrm{margin}}$ | contribution-margin floor (5 currency units) |
| $\mathbf{B}_t$, $\mathbf{L}_t$ | posterior precision matrix and its Cholesky factor |
| $\pi_0$, $\pi_e$ | logging policy and evaluated policy |
| $\hat\mu(\mathbf{x}, a)$ | XGBoost reward model used by DM and DR |
| $r^{*}$ | simulator-true expected reward (oracle) |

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

## Repository layout

```text
configs/config.yaml          action space, guardrails, reward, GPU model and LLM hyper-parameters
src/utils/                   output_manager (outputs/ tree + manifest), gpu_utils, logging_utils, llm_client, config
src/data/                    action_space (z_a, 181-arm registry), synthetic_generator (simulator), feature_engineering (phi)
src/guardrails/              action_masking (vectorised A_t + reasons)
src/models/                  linear_thompson_gpu, neural_thompson_gpu, offline_cql_gpu, reward_propensity_gpu
src/evaluation/              ope_estimators, plots, feature_visualizer
src/pipeline/                train_pipeline (train + evaluate), inference_engine, policies
src/flow_report.py           builds outputs/metrics/end_to_end_flow.json (stage metrics and worked examples)
api/app.py                   Flask + Swagger
ui/streamlit_app.py          6-tab workbench (+ flow_tab.py)
scripts/                     run_e2e, capture_screenshots, build_readme_flow
presentation/                65-slide deck (build_deck.py, glossary.py, deck_lib.py) and its generated .pptx
tests/                       guardrails + math, API + artifacts, Playwright
```

### `outputs/` guide

Created and indexed by `OutputManager` (`outputs/manifest.json`); the content is git-ignored, folders are kept with `.gitkeep`.

| Folder | Contents |
|---|---|
| `models/` | `linear_thompson_gpu.pt` (L, B, θ̂), `neural_thompson_gpu.pt`, `offline_cql_gpu.pt`, `xgb_reward_nuisance.json`, `xgb_propensity_model.json`, `feature_preprocessor.joblib` (+ `xgb_conversion_model.json`, `xgb_optout_model.json`) |
| `plots/` (300 DPI) | cumulative regret, Neural-TS loss, CQL Bellman / conservative loss, OPE comparison with CIs, uplift-vs-opt-out Pareto, calibration |
| `feature_visualizations/` | dormancy and seasonality, fatigue decay, arm-allocation heatmap, guardrail funnel, TreeSHAP importance |
| `screenshots/` | Swagger UI with a live call + the 6 Streamlit tabs (Playwright, 1920 px wide) |
| `metrics/` | `training_history.jsonl`, `ope_evaluation_summary.json`, `policy_kpi_comparison.csv`, `guardrail_audit_stats.json`, `inference_latency_bench.json`, `training_summary.json`, `online_regret_summary.json`, `end_to_end_flow.json`, `sample_inference_demo.json` |
| `logs/` | `pipeline_execution.log`, `api_requests.jsonl`, `llm_generation.jsonl` |

## Design notes and limitations

* **Simulator, not production data.** `synthetic_generator.py` contains the hidden response model (seasonality, fatigue decay, price elasticity, channel/theme/window effects, opt-outs). A conversion's `delay_days` is recorded for attribution but does not postpone the trajectory's termination. Constants (e.g. $\lambda_{\text{unsub}}=0.15$, 1% base conversion) were chosen so touches are sometimes, but not always, worth sending.
* **Rewards are sparse**; the simple Linear-TS is the strongest policy by net reward, Neural-TS by conversions. Online cold-start regret curves are still near-linear after 30k decisions (see `MATHEMATICAL_FORMULATION.md` §8).
* **OPE scope**: per-decision value on the logged state distribution, user-clustered CIs; DR is biased when the reward model is poor on weakly covered arms (visible for Neural-TS and CQL).
* **Feedback checkpoints overwrite `outputs/models/*.pt`**; the API tests snapshot and restore them. `run_e2e.py` itself sends two feedback events at the end, so the saved posteriors carry 2 online updates beyond the offline fit.
* Quiet hours: a send window is blocked if it overlaps the channel's quiet hours *or* has already ended at the customer's local hour.

## Documentation map

| Document | What it covers |
|---|---|
| `README.md` (this file) | architecture, per-stage flows, metrics, model comparison, formulas |
| [`MATHEMATICAL_FORMULATION.md`](MATHEMATICAL_FORMULATION.md) | full derivations, proofs of the guardrail guarantee and the posterior updates |
| `presentation/Dynamic_WinBack_NBA_End_to_End.pptx` | 65-slide deck: flow, models, scenarios from the Streamlit screenshots, appendix, glossary |
| Swagger UI `/apidocs` | live API contract |
| Streamlit tab 6 | the same stage metrics and examples, interactive |
