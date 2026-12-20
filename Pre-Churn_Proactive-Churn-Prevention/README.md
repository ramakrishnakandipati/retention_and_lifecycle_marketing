# Proactive Churn Prevention via Time-to-Event (Survival) Modeling

GPU-accelerated survival analytics for **hotel loyalty** and **subscription retail**: predict *when* a customer is likely to churn, intervene only where it is profitable, and explain/communicate the decision with a local LLM.

- **Models:** Cox PH (lifelines), Random Survival Forest (scikit-survival), XGBoost-GPU `survival:cox` / `survival:aft`, DeepSurv & DeepHit (PyTorch CUDA + AMP), IPCW-calibrated ensemble.
- **Decision engine:** four lifecycle quadrants with a net-margin guardrail and budget-capped targeting.
- **Serving:** Flask + Swagger (`/apidocs`), 6-tab Streamlit workbench (incl. an end-to-end flow tab). **LLM:** `qwen3-vl-30b-a3b-instruct` via an OpenAI-compatible endpoint (default `http://127.0.0.1:1234/v1`) with deterministic offline fallback.

## Quickstart
```bash
pip install -r requirements.txt
bash run_e2e.sh            # data -> train -> eval -> pytest -> API+UI+Playwright -> README update  (add --quick for a ~1 min smoke run)
python -m src.pipeline.train_and_evaluate   # pipeline only
python -m api.app                           # API on :5000
streamlit run app/streamlit_app.py          # UI on :8501
```
Env: `LOCAL_LLM_BASE_URL`, `LOCAL_LLM_MODEL`, `CHURN_OUTPUT_DIR`. Everything is written to `outputs/` (`data`, `models`, `plots`, `feature_visualizations`, `metrics`, `screenshots`, `logs`).

## Architecture
```mermaid
flowchart LR
  G[Synthetic right-censored data] --> F[Velocity features + LLM sentiment]
  F --> M[Cox - RSF - XGB-GPU - DeepSurv/DeepHit GPU]
  M --> E[IPCW ensemble]
  E --> D[Guardrail engine]
  D --> A[Flask API]
  D --> U[Streamlit]
```
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/MATHEMATICAL_FORMULATION.md](docs/MATHEMATICAL_FORMULATION.md), [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

## Key equations
$$S(t \mid \mathbf{x}) = \exp\left(-\int_0^t h(u \mid \mathbf{x})\,du\right),\qquad h(t\mid\mathbf x)=-\frac{d}{dt}\ln S(t\mid\mathbf x),\qquad H(t\mid\mathbf x)=-\ln S(t\mid\mathbf x)$$

$$h(t \mid \mathbf{x}_i) = h_0(t)e^{\boldsymbol{\beta}^\top \mathbf{x}_i},\qquad \ell(\boldsymbol{\beta}) = \sum_{i: \delta_i = 1} \Big[ \boldsymbol{\beta}^\top \mathbf{x}_i - \ln \sum_{j \in \mathcal{R}(t_i)} e^{\boldsymbol{\beta}^\top \mathbf{x}_j} \Big]$$

$$\mathcal{L}_{\text{DeepSurv}}(\theta) = -\frac{1}{N_{\delta=1}} \sum_{i: \delta_i = 1} \Big( g_\theta(\mathbf{x}_i) - \ln \sum_{j \in \mathcal{R}(t_i)} e^{g_\theta(\mathbf{x}_j)} \Big) + \lambda \|\theta\|_2^2,\qquad \ln T_i = \mu + f_\theta(\mathbf{x}_i) + \sigma \epsilon_i$$

$$C = \frac{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\mathbb{I}(\hat{r}_i > \hat{r}_j)\,\delta_i}{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\delta_i},\qquad \text{IBS} = \frac{1}{t_{\max}} \int_0^{t_{\max}} \text{BS}(t)\,dt$$

$$\text{Trigger}_i(t) = \mathbb{I}\big(\hat{S}(t \mid \mathbf{x}_i) < \tau_{\text{seg}}\big) \land \mathbb{I}\Big(\tfrac{\partial \hat{h}}{\partial t} > 0\Big),\qquad \Delta \hat{S}_i \cdot \widehat{\text{pLTV}}_i > C_{\text{inc}}(a_i) + \hat{S}\cdot C_{\text{cann}}(a_i)$$

$$\Delta \mathbb{E}[T_i \mid a_i] = \int_0^{T_{\max}} \Big(\hat{S}(u \mid \mathbf{x}_i, \text{do}(a_i)) - \hat{S}(u \mid \mathbf{x}_i, \text{do}(0))\Big)\,du$$

## Lifecycle quadrants
| Quadrant | Rule | Action |
|---|---|---|
| PROACTIVE_SAVE | $\hat S<0.65$, $\partial_t\hat h>0$, net margin $>0$ | cheapest-best tier (Concierge / 500 Bonus Points / 10% Rebate) |
| SURE_THING | $\hat S\ge0.80$ | suppress promo, zero-cost nudge |
| WATCHLIST | otherwise | no incentive, re-score daily |
| LOST_CAUSE | $\hat S<0.25$ and unprofitable | block subsidies |

## Honest notes
- All data is **synthetic**; KPIs (tenure lift, spend saved) are measured against the generator's ground-truth hazards and *assumed* offer effects in `config/config.yaml`. They demonstrate the method, not production lift. The 12-18% / 30-45% targets are reported as measured, never forced.
- Because the generator is Weibull-PH, Cox PH is naturally competitive; the benchmark is not evidence about real data.
- RAPIDS/cuDF is not used (unsupported on native Windows); GPU work uses PyTorch and XGBoost-CUDA.

## Benchmark results
## End-to-end flow (Streamlit tab 6)

Tab 6 runs **real held-out customers** (four per vertical, one per lifecycle quadrant) through every stage and shows that stage's quality metric next to the customer's result:

| Stage | What happens | Stage metrics shown |
|---|---|---|
| 1 Ingest | raw behaviour, ticket text, pLTV, observed (untreated) outcome | episodes (50,000), censoring (32%) |
| 2 Features | velocity features, LLM/lexicon sentiment, z-scores, Cox log-hazard contribution per feature | Cox Uno C 0.718 |
| 3 Survival models | S(7/30/90/180d) from all six families + ensemble, S(t) and h(t) curves | per-model Uno C / IBS / AUC(t), model agreement (S30 spread), risk percentile |
| 4 Guardrails | trigger rule (S<tau and rising hazard), per-offer margin test, quadrant | quadrant share of portfolio |
| 5 Action | offer, expected tenure lift, counterfactual S(t), concierge copy | net margin delta, incentive cost |
| 6 Overall | portfolio KPIs and all eight examples side by side | Uno C 0.721, IBS 0.150, tenure lift 18.1%, spend saved 56.3% |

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

Per-customer margins are small by design: the guardrail only acts when the expected 90-day gain exceeds cost plus cannibalisation. All data is synthetic.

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
