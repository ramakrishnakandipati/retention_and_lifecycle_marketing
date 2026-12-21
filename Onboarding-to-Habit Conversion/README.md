# Onboarding-to-Habit Conversion (Second-Order Activation)

GPU-accelerated system that predicts whether a first-time customer (E-Commerce or Hospitality) places a **second order within 60 days**, explains why with TreeSHAP, routes the customer through a **Propensity x Friction guardrail policy**, and uses a local **Qwen3-VL-30B-A3B** model for personalised journey copy and executive diagnostics (deterministic template fallback when the LLM server is offline).

## Math at a glance
Windows and target:
$$\mathcal W_{obs}=[T_0,T_0+\Delta t],\ \Delta t=48\text{h};\quad \mathcal W_{target}=(T_0+\Delta t,T_0+60\text{d}];\quad Y_i=\mathbb I\big(\exists\,o_{i,2}:t(o_{i,2})\in\mathcal W_{target}\big)$$
Markov baseline: $\hat P_{uv}=\frac{N_{uv}+\alpha}{\sum_{w}(N_{uw}+\alpha)}$, $\ \mathcal L_{Markov}=\frac1{L-1}\sum_t\log\hat P_{S_t,S_{t+1}}$.
SASRec: $\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\big(QK^\top/\sqrt{d_k}+M\big)V$, $M_{jk}=-\infty\cdot\mathbb I(k>j)$, $\mathcal L_{seq}=-\sum_t\log\hat p(s_{t+1}\mid s_{\le t})$, $\mathbf z_i^{seq}\in\mathbb R^{32}$.
Scoring: $\mathbf x_i=[\mathbf x^{tab}\parallel\mathbf x^{friction}\parallel\mathbf z^{seq}]$, $f=\sum_m\eta h_m$, $\hat p_i=\sigma(af+b)$; $\mathrm{ECE}=\sum_b\frac{|B_b|}{N}|\mathrm{acc}-\mathrm{conf}|$.
Explanation and policy: $f=\phi_0+\sum_j\phi_{i,j}$, $\Phi_i^{friction}=\sum_{j\in\mathcal F}\max(0,-\phi_{i,j})$, and
$\mathbb E[\Delta CM_i(a)]=(\hat p_i(a)-\hat p_i(0))\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)$.
Full specification: [docs/MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md).

<!-- ARCH:START -->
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


<!-- ARCH:END -->

## Quickstart
```bash
pip install -e .[viz,test]        # install a CUDA build of torch first for GPU
playwright install chromium       # for the UI test
cp .env.example .env              # LLM_BASE_URL defaults to http://127.0.0.1:1234 (LM Studio)
python run_end_to_end.py          # ~30 s on an RTX 3090 for 60k customers; --quick for a smoke run
pytest tests/ -v                  # leakage, GPU models, policy, Flask API, Streamlit (Playwright)
python api/app.py                 # API on :5000, Swagger at /apidocs
streamlit run app/streamlit_app.py   # 6-tab workbench on :8501
python scripts/capture_screenshots.py   # refresh outputs/screenshots/
```
Other LLM servers (vLLM, llama.cpp, Ollama, SGLang): set `LLM_BASE_URL` / `LLM_MODEL_NAME`; the client appends `/v1` if absent.

## Results and model comparison
Exact figures from the latest run (overall metrics plus every stage) are in the *End-to-end flow* section below.

<!-- CMP:START -->
All rows are scored on the same out-of-time test cohort. Generated from `outputs/metrics/model_comparison.json` (written by `run_end_to_end.py`).

### Metric guide
| Metric | Meaning | Good direction | Use here |
|---|---|---|---|
| ROC-AUC | chance a random repeater is ranked above a random non-repeater (0.5 = chance) | higher | overall ranking quality |
| PR-AUC | area under precision-recall; compare with the base rate | higher | ranking when repeaters are a minority |
| Top-decile lift | repeat rate in the top 10% of scores divided by the overall rate | higher | targeting efficiency |
| Brier | mean squared error of the probabilities | lower | accuracy of probabilities |
| ECE | weighted gap between predicted and observed rates in 10 bins | lower | calibration |
| Net CM | expected contribution margin after incentive and channel cost | higher | policy value |

### Predictive models
| Model | Stage | ROC-AUC | PR-AUC | Top-decile lift | Brier | ECE | Note |
|---|---|---|---|---|---|---|---|
| Base rate (no model) | 6 Scorer | 0.494 | 0.267 | 1.00x | 0.197 | 0.0090 | constant train prevalence |
| Markov 1st-order LL | 4 Markov | 0.393 | 0.210 | 0.30x | - | - | AUC<0.5: inverse signal |
| Markov 2nd-order LL | 4 Markov | 0.407 | 0.213 | 0.29x | - | - | AUC<0.5: inverse signal |
| Logistic regression (tabular) | 6 Scorer | 0.767 | 0.562 | 2.54x | 0.160 | 0.0084 | CPU |
| XGBoost tabular-only | 6 Scorer | 0.765 | 0.560 | 2.53x | 0.160 | 0.0089 | Tower 1 only |
| XGBoost tabular + Markov | 6 Scorer | 0.764 | 0.559 | 2.50x | 0.161 | 0.0080 |  |
| XGBoost SASRec embedding only | 5 SASRec | 0.735 | 0.498 | 2.21x | 0.170 | 0.0103 | Tower 2 only |
| Hybrid two-tower, raw GBDT | 6 Scorer | 0.764 | 0.554 | 2.48x | 0.161 | 0.0113 | uncalibrated |
| **Hybrid two-tower + Platt** | 6 Scorer | 0.764 | 0.554 | 2.48x | 0.161 | 0.0090 | production default |
| Hybrid two-tower + Isotonic | 6 Scorer | 0.763 | 0.539 | 2.47x | 0.161 | 0.0090 |  |
| LightGBM hybrid + Platt | 6 Scorer | 0.764 | 0.555 | 2.50x | 0.161 | 0.0082 | CPU fallback |

Bold = production configuration. Markov rows are rank scores, not probabilities, so Brier and ECE are not defined.

### How to read the comparison
- **Baselines.** The constant base-rate model sits at 0.49 AUC. Both Markov scores are **below 0.5** (0.393 and 0.407): customers who follow typical paths are *less* likely to return, so typicality is an inverse signal. It is still useful as a feature because trees can use the direction.
- **Tabular signal dominates.** Logistic regression (0.767), tabular XGBoost (0.765) and the hybrid (0.764) are within about 0.004 AUC. The synthetic relationships are close to additive, so a linear model keeps up. The best single row is *Logistic regression (tabular)*.
- **Sequence tower.** SASRec embeddings alone reach 0.735 AUC (0.498 PR-AUC), so the sequence carries real signal, but adding it to the tabular counts does **not** raise AUC. Expect more value from real clickstreams with richer order effects; keep the tower because it is label-free and cheap.
- **Calibration.** Raw GBDT ECE is 0.0113; Platt gives 0.0090; isotonic gives 0.0090 with PR-AUC 0.539 (ties from the step function). Platt is the default because it keeps ranking and improves ECE slightly.
- **Recommendation.** Ship the hybrid for the explanation stack (SHAP, friction index, embeddings), but keep logistic regression as the standing benchmark: if a future model does not beat it on real data, prefer the simpler one.

### Policy comparison (same 15,000 test customers)
| Policy | Repeat lift | Net CM | Subsidy saved | Note |
|---|---|---|---|---|
| No program | 0.0% | $0 | $0 | control |
| Blanket Replenishment_Nudge | 12.0% | $39,192 | $0 | everyone, no guardrail |
| Blanket Service_Recovery | 18.0% | $27,663 | $0 | everyone, no guardrail |
| Propensity-only router | 5.3% | $27,599 | $14,272 | ignores friction, no guardrail |
| Propensity x Friction, no guardrail | 7.6% | $25,841 | $11,996 | 4-quadrant matrix |
| Propensity x Friction + margin guardrail | 5.6% | $41,586 | $11,356 | production policy |

- The **guardrail policy earns $41,586**, which is $2,394 more than the best blanket policy and $15,745 more than the same router without the guardrail.
- Blanket actions give the most lift (12% for the nudge) but spend on everyone; the guardrail trades some lift (5.6%) for margin and avoided discount subsidy ($11,356).
- **Caveat:** per-action lifts and costs are assumptions in `configs/config.yaml`, so all lift and margin figures are simulated. Confirm them with a holdout A/B before acting.

### Model catalogue
| # | Model | Role | Framework | Input -> output |
|---|---|---|---|---|
| 1 | Markov 1st/2nd order | baseline and 2 features | PyTorch CUDA tensors | token path -> mean log-likelihood |
| 2 | SASRec | sequence tower | PyTorch CUDA, bf16 | tokens -> 32-d embedding |
| 3 | Logistic regression | linear benchmark | scikit-learn | tabular -> probability |
| 4 | XGBoost tabular-only | tower 1 ablation | XGBoost CUDA | tabular + friction -> probability |
| 5 | XGBoost hybrid | production scorer | XGBoost CUDA | tab + z_seq + Markov -> margin |
| 6 | LightGBM hybrid | CPU fallback | LightGBM | same features -> probability |
| 7 | Platt / isotonic | calibration | scikit-learn | margin -> calibrated probability |
| 8 | TreeSHAP | explainer | XGBoost `pred_contribs` | features -> per-feature contributions |
| 9 | Router + guardrail | decision policy | NumPy rules | propensity, friction, margin, pLTV -> action |
| 10 | Qwen3-VL-30B-A3B | message writer | local OpenAI-compatible server | action + drivers -> copy |

<!-- CMP:END -->

Honest notes:
- **Two-tower ablation:** on this synthetic data the SASRec tower adds **no measurable AUC** over tabular features alone (tabular-only vs hybrid AUC in Stage 6 differ by about 0.002 or less), and the Markov typicality score alone has AUC below 0.5 (inverse relation). The sequence signal in the generator is mostly captured by event-count features. Expect different behaviour on real clickstreams; the ablation is reported in the UI (Tab 3).
- **Calibration:** XGBoost log-loss output is already well calibrated here, so Platt/isotonic do not improve ECE; they are kept as the contract and for drifted cohorts.
- **Policy lift is simulated.** The data has no counterfactual, so per-action lifts and costs in `configs/config.yaml` are assumptions. The +8-14% KPI target is not demonstrated by this repo; validate with the holdout A/B (Tab 5 sizing calculator). Default policy gives about +5-6% versus +12% for a blanket nudge, but with higher net contribution margin and about $11-12k of subsidy avoided on the 15k test customers.
- `torch.compile` is skipped when Triton is unavailable (e.g. native Windows).

## End-to-end flow with metrics and worked examples
Generated from `outputs/metrics/flow_report.json` by `scripts/build_readme_flow.py`; the same content is interactive in Streamlit Tab 6 ("End-to-End Flow"). Regenerate with `python run_end_to_end.py && python scripts/capture_screenshots.py && python scripts/build_readme_flow.py`.

<!-- FLOW:START -->
### Overall metrics (out-of-time test cohort, 15,000 customers)
| ROC-AUC (E / H) | PR-AUC (base 26.9%) | Brier | ECE | Top-decile lift | Top-30% capture | Simulated repeat lift | Net CM | vs blanket | Subsidy saved |
|---|---|---|---|---|---|---|---|---|---|
| 0.764 (0.760 / 0.758) | 0.554 | 0.161 | 0.009 | 2.48x | 57% | 5.6% (assumed effects) | $41,586 | +2,394 | $11,356 |

Pipeline runtime 36s on NVIDIA GeForce RTX 3090.

### Four worked customers (same four are traced through every stage)
| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Customer id |20633|4213|7832|14876|
| Calibrated 60d propensity |8.0%|80.1%|8.4%|73.0%|
| Action |Low_Cost_Cadence|Suppress_Discount|Low_Cost_Cadence|Suppress_Discount|
| Actual outcome |no repeat|repeated|no repeat|no repeat|

### Stage 1: data
60,000 customers (E 35,835 / H 24,165), 86,151 orders, 2,745,510 raw events; repeat rate E 30.1% / H 22.1%.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| First-order value |70|140|134|198|
| Categories |2|6|2|2|
| Discount |31%|10%|10%|16%|
| Delay vs promise (h) |+55.99|+4.43|+2.48|+0.12|
| Issue reported |1|0|1|0|
| Raw events (7d) |48|48|48|48|

### Stage 2: T0+48h cutoff and target
1,021,353 of 2,745,510 events kept (1,724,157 dropped), max kept hour 48.0, 5,565 post-cutoff app installs hidden, target equals generator ground truth in 100.0%; split {'train': 36000, 'calib': 9000, 'test': 15000}.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Events kept / dropped |13 / 35|29 / 19|19 / 29|29 / 19|
| Install visible |False|True|False|True|
| Later orders (day) |[84.4]|[30.7]|none|[66.7]|
| Target Y |0|1|0|0|

### Stage 3: features
23 tabular/friction features, 57 model columns; mean 17.0 events in 48h, 36.8% installed the app within 48h, 39% late, 11% reported an issue.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| category_breadth |2.0|6.0|2.0|2.0|
| app_installed_48h |0.0|1.0|0.0|1.0|
| n_events_48h |13.0|29.0|19.0|29.0|
| browse_depth |1.0|7.0|3.0|11.0|
| sla_delta_hours |55.986|4.43|2.475|0.12|
| support_contacts_48h |4.0|1.0|14.0|0.0|

### Stage 4: Markov path likelihood
Train mean log-likelihood 1st/2nd order -2.363 / -2.212; AUC alone 0.393 / 0.407 (below 0.5: inverse signal).

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| LL 1st-order |-2.078|-2.601|-1.529|-2.612|
| LL 2nd-order |-1.799|-2.455|-1.137|-2.354|
| vs train mean |+0.285|-0.238|+0.833|-0.250|

### Stage 5: SASRec sequence tower
19,476 parameters, 8 epochs, next-action CE 3.17 to 2.25, next-action accuracy 25.4% on test; 32-d embedding.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| ||z_seq|| |5.06|5.06|5.94|5.34|

### Stage 6: GPU XGBoost + calibration (platt)
ROC-AUC 0.764, PR-AUC 0.554, Brier 0.161, ECE 0.0090 (raw 0.0113), 73 boosting rounds; tabular-only AUC 0.765 vs hybrid 0.764.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Margin f(x) |-2.42|+1.26|-2.37|+0.88|
| p raw |8.2%|77.9%|8.6%|70.7%|
| p calibrated |8.0%|80.1%|8.4%|73.0%|

### Stage 7: TreeSHAP
Additivity max error 1.4e-06; friction index p50 / p90 = 0.012 / 0.226; top global driver: Affinity actions (cart/wishlist/loyalty...).

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Friction index |0.381|0.012|0.538|0.029|
| Affinity index |0.174|2.179|0.226|1.861|
| Top positive |Category breadth (+0.13)<br>Behavioural embedding dim 6 (+0.01)|Affinity actions (cart/wishlist/loyalty...) (+1.24)<br>Category breadth (+0.38)|Discount depth on first order (+0.43)<br>Category breadth (+0.16)|Affinity actions (cart/wishlist/loyalty...) (+1.39)<br>Discount depth on first order (+0.12)|
| Top negative |Affinity actions (cart/wishlist/loyalty...) (-0.63)<br>Delay (normalised) (-0.18)|Behavioural embedding dim 2 (-0.03)<br>Behavioural embedding dim 7 (-0.02)|Affinity actions (cart/wishlist/loyalty...) (-0.74)<br>Delay (normalised) (-0.22)|Behavioural embedding dim 13 (-0.07)<br>Behavioural embedding dim 26 (-0.05)|

### Stage 8: policy with margin guardrail
Repeat lift 5.6% (blanket 12.0%), net CM $41,586 (blanket $39,192), subsidy saved $11,356, 43% guardrail fallbacks, A/B size 13,131 per arm. Action mix: Low_Cost_Cadence 43%, No_Action 0%, Replenishment_Nudge 27%, Service_Recovery 11%, Suppress_Discount 19%.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Quadrant |low_p_high_f|high_p_low_f|low_p_high_f|high_p_low_f|
| Matrix action |Service_Recovery|Suppress_Discount|Service_Recovery|Suppress_Discount|
| Final action |Low_Cost_Cadence|Suppress_Discount|Low_Cost_Cadence|Suppress_Discount|
| E[dCM] $ |0.25|2.12|0.65|0.63|

### Stage 9: Qwen3-VL message (4 from LLM, 0 template fallbacks)
- **E-com at-risk**: Hi Alex, we noticed you’ve been exploring great finds—your cart and wishlist show some strong interests. We’re here to help with any issues you’ve reported. Let’s keep the momentum going with personalized picks just for you.
- **E-com habit-prone**: Hi Alex, we noticed you’ve been exploring great options—especially in your favorite categories. To make your next purchase even better, we’re reserving some exclusive deals just for you. Let’s get you what you love, faster.
- **Hotel at-risk**: Hi Alex, we noticed you’ve been exploring great options—let’s help you finalize your choices smoothly. We’ll keep your favorites handy and ensure a seamless checkout experience with quick delivery. Ready when you are!
- **Hotel habit-prone**: Hi Alex, we’ve adjusted your experience to focus on rewards and loyalty—no discount needed. We noticed you’re already engaging deeply with our offerings, so we’ll keep the perks coming through your wishlist and future purchases. Welcome back anytime!

### Streamlit screenshots

![01_overview_math](outputs/screenshots/01_overview_math.png)
![02_data_leakage](outputs/screenshots/02_data_leakage.png)
![03_model_diagnostics](outputs/screenshots/03_model_diagnostics.png)
![04_customer_simulator](outputs/screenshots/04_customer_simulator.png)
![05_policy_roi](outputs/screenshots/05_policy_roi.png)
![06_end_to_end_flow_1](outputs/screenshots/06_end_to_end_flow_1.png)
![06_end_to_end_flow_2](outputs/screenshots/06_end_to_end_flow_2.png)
![06_end_to_end_flow_3](outputs/screenshots/06_end_to_end_flow_3.png)
![07_scenario_ecom_late_delivery](outputs/screenshots/07_scenario_ecom_late_delivery.png)
![08_scenario_hotel_slow_checkin](outputs/screenshots/08_scenario_hotel_slow_checkin.png)
<!-- FLOW:END -->

## Layout
`run_end_to_end.py` orchestrator · `configs/config.yaml` · `src/{utils,data,features,models,policy,evaluation}` · `src/inference.py` shared serving layer (single GPU worker thread) · `api/app.py` Flask + Flasgger · `app/streamlit_app.py` 6-tab workbench · `scripts/` (screenshots, README flow) · `tests/` · `outputs/` generated artifacts (models, metrics, plots, logs).


## Presentation

A 47-slide end-to-end deck (flow, all models and comparisons, overall/flow/stage metrics, scenario stories from the Streamlit screenshots, appendix, glossary and abbreviations) is in `presentation/Onboarding_to_Habit_End_to_End.pptx`. Rebuild it after a pipeline run with `python presentation/build_deck.py`.
