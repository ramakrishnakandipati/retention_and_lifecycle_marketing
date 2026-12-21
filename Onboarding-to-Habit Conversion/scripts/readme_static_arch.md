## Architecture

### System view
Four layers: **data and leakage control**, **modelling (two towers + baselines)**, **decisioning (explain, route, write)** and **serving (Flask API, Streamlit, tests)**. Everything on the GPU path runs on CUDA; the LLM is an optional local HTTP service.

```mermaid
flowchart TB
  subgraph DATA[1 Data and leakage control]
    D1[Orders, 7d clickstream, delivery/check-in SLA] --> D2[T0+48h cutoff and out-of-time split]
    D2 --> D3[Target Y: 2nd order in 48h to 60d]
  end
  subgraph MODEL[2 Modelling - GPU]
    F1[Tabular + friction features]
    F2[Token sequences]
    F2 --> M1[Markov 1st/2nd order LL]
    F2 --> M2[SASRec transformer bf16, output z_seq 32-d]
    F1 --> H[Hybrid XGBoost CUDA]
    M1 --> H
    M2 --> H
    H --> C[Platt calibration gives propensity]
  end
  subgraph DEC[3 Decisioning]
    C --> E[TreeSHAP drivers + friction index]
    C --> R[Propensity x Friction router]
    E --> R
    R --> G[Margin guardrail: expected net CM positive]
    G --> L[Qwen3-VL message / template fallback]
  end
  subgraph SRV[4 Serving and QA]
    A[Flask API + Swagger]
    U[Streamlit 6-tab workbench]
    T[pytest + Playwright]
  end
  D2 --> F1
  D2 --> F2
  L --> A
  L --> U
```

### What each layer does, step by step
1. **Data.** `src/data/synthetic_generator.py` creates 60k customers across E-Commerce and Hospitality with a hidden habit trait and friction (late delivery, slow check-in, issues). Only the post-48h ordering process depends on those hidden traits, so the label is genuine and not leaked into features. 7 days of clickstream are generated on purpose, so the cutoff has something to remove.
2. **Cutoff and target.** `src/features/temporal_splitter.py` drops every event after $T_0+48$h, builds $Y$ from orders in $(T_0+48\text{h},T_0+60\text{d}]$ and splits out-of-time by first-order date (train 60%, calibration 15%, test 25%). Leakage assertions run in training, tests and at serving time.
3. **Features.** `tabular_features.py` builds 25 tabular/friction columns, each tagged *friction*, *affinity* or *neutral* for the SHAP friction index. `sequence_builder.py` turns 48h events into padded token sequences.
4. **Markov baseline.** `markov_baseline.py` counts transitions on the GPU (`index_put_`), applies Laplace smoothing and scores each path by mean log-likelihood (1st and 2nd order). Used as a baseline and as two extra features.
5. **SASRec tower.** `sequence_encoder.py` is a 2-layer, 4-head causal transformer trained label-free on next-action prediction using the train cohort only; the masked mean of its states is a 32-d embedding $\mathbf z^{seq}$.
6. **Hybrid scorer.** `tabular_scorer.py` trains XGBoost (`hist`, CUDA) on $[\mathbf x^{tab}\parallel\mathbf x^{friction}\parallel\mathbf z^{seq}\parallel \text{Markov LL}]$ with early stopping, then fits Platt (or isotonic) calibration on the separate calibration cohort.
7. **Explain.** `explainer.py` computes exact TreeSHAP on GPU, the friction index $\Phi$ and the top positive and negative drivers.
8. **Decide.** `activation_engine.py` maps propensity and friction to one of four actions, then the guardrail downgrades any action whose expected net contribution margin is not positive (fallback `Low_Cost_Cadence`, then `No_Action`).
9. **Write.** `llm_client.py` asks the local Qwen3-VL for a message and journey conditioned on the drivers (never showing scores) and falls back to templates when the server is offline.

### Serving architecture
```mermaid
flowchart LR
  Client[Client / CRM] -->|REST| API[Flask + Flasgger :5000]
  Analyst[Analyst browser] --> ST[Streamlit :8501]
  API --> PRED[src/inference.Predictor]
  ST --> PRED
  PRED --> W[Single GPU worker thread]
  W --> ART[(outputs/models: SASRec, Markov, XGBoost, calibrator)]
  PRED --> LLM[LM Studio :1234 Qwen3-VL]
  LLM -. offline .-> TPL[Template fallback]
```
`Predictor` is shared by the API and the UI. All CUDA model loading and scoring runs on one daemon worker thread because an XGBoost CUDA booster used from a different thread than the one that created it crashes the process; booster handles are released at exit.

Details, leakage rules and API contracts: [docs/ARCHITECTURE_AND_DATAFLOW.md](docs/ARCHITECTURE_AND_DATAFLOW.md). Policy matrix and A/B design: [docs/GUARDRAIL_POLICY.md](docs/GUARDRAIL_POLICY.md).

### API at a glance
| Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | status, GPU, model manifest, LLM connectivity |
| `POST /api/v1/predict` | propensity, Markov LL, friction index, drivers, action, expected net CM, optional message |
| `POST /api/v1/predict/batch` | up to 20,000 customers with action and decile summary |
| `POST /api/v1/generate-journey` | journey copy from drivers (LLM or template) |
| `GET /api/v1/metrics` | evaluation, policy, leakage audit, calibration, decile lift, ROI grid |

## Flow diagrams per stage
Each stage lists input, processing, output and the guardrail that protects it. Metrics and four traced customers for every stage follow in [End-to-end flow with metrics](#end-to-end-flow-with-metrics-and-worked-examples).

### Stage 1: data generation
```mermaid
flowchart LR
  A[Latent habit + friction] --> B[First order: value, items, categories, discount, margin]
  A --> C[SLA delay or check-in wait, issue, support contacts]
  A --> D[7d clickstream tokens]
  A --> E[Later orders - label process]
  B & C & D & E --> F[(orders, events, friction tables)]
```
Output: one row per customer plus event and order tables. Only stage 2 may read the later orders.

### Stage 2: cutoff and target
```mermaid
flowchart LR
  A[events] --> B{within 48h of T0?}
  B -- yes --> C[observation events]
  B -- no --> X[discarded, installs hidden]
  O[orders] --> Y[Y = 1 if order in 48h..60d]
  C --> S[out-of-time split train/calib/test]
  Y --> S
```
Guardrail: `assert_no_leakage` checks the maximum kept event hour is 48 or less and that the target uses only later orders.

### Stage 3: tabular and friction features
```mermaid
flowchart LR
  C[observation events + first order + friction] --> T1[value, items, category breadth, discount depth, margin]
  C --> T2[SLA delta, ratio, z-score, late flag, issue flag, support contacts]
  C --> T3[48h app adoption, browse depth, event counts]
  T1 & T2 & T3 --> TAG[friction / affinity / neutral tags] --> X[(feature matrix)]
```

### Stage 4: GPU Markov baseline
```mermaid
flowchart LR
  S[token paths, train only] --> N[count N_uv on GPU via index_put_]
  N --> P[Laplace smoothing gives P_uv]
  P --> LL[mean log-likelihood per customer, 1st and 2nd order]
  LL --> F[2 features + baseline score]
```

### Stage 5: SASRec sequence tower
```mermaid
flowchart LR
  S[padded tokens] --> E[embedding + positions]
  E --> A[2 causal attention blocks, 4 heads, bf16]
  A --> H[next-action head: CE loss, label-free, train only]
  A --> Z[masked mean gives z_seq 32-d]
```

### Stage 6: hybrid scoring and calibration
```mermaid
flowchart LR
  X[tab + friction] --> V[concat]
  Z[z_seq] --> V
  M[Markov LL] --> V
  V --> G[XGBoost CUDA, early stopping on latest 12% of train]
  G --> F[margin f x]
  F --> K[Platt / isotonic fitted on calibration cohort]
  K --> P[propensity 60d]
```

### Stage 7: TreeSHAP and friction index
```mermaid
flowchart LR
  G[XGBoost booster] --> PC[pred_contribs on GPU]
  PC --> PHI[phi per feature, sums to margin]
  PHI --> FI[friction index = sum of negative phi over friction features]
  PHI --> TOP[top positive / negative drivers]
```

### Stage 8: policy with margin guardrail
```mermaid
flowchart TD
  P[propensity] --> Q{p at or above p_high?}
  F[friction index] --> R{friction at or above f_high?}
  Q --> M[quadrant]
  R --> M
  M --> A1[high p, low f: Suppress_Discount]
  M --> A2[high p, high f: Service_Recovery]
  M --> A3[low p, high f: Service_Recovery]
  M --> A4[low p, low f: Replenishment_Nudge]
  A1 & A2 & A3 & A4 --> G{expected net CM above min margin?}
  G -- yes --> OUT[planned action]
  G -- no --> LC{cadence net CM positive?}
  LC -- yes --> OUT2[Low_Cost_Cadence]
  LC -- no --> NA[No_Action]
```

### Stage 9: message and journey
```mermaid
flowchart LR
  A[action + domain + top friction/affinity drivers] --> PR[prompt: no scores shown]
  PR --> L{Qwen3-VL reachable?}
  L -- yes --> LLM[message + journey]
  L -- no / circuit open --> T[template fallback]
  LLM & T --> OUT[advisory copy; policy, not LLM, decides who is contacted]
```

