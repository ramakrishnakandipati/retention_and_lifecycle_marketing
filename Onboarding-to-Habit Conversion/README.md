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

## Architecture
```mermaid
flowchart LR
  D[Synthetic orders + 7d clickstream + friction] --> K[T0+48h cutoff + leakage assertions]
  K --> T[Tabular/friction features]
  K --> S[Token sequences]
  S --> MK[GPU Markov LL]
  S --> SA[SASRec GPU bf16 -> z_seq]
  T --> G[XGBoost CUDA + Platt/Isotonic]
  MK --> G
  SA --> G
  G --> SH[TreeSHAP friction index]
  G --> PL[Propensity x Friction router + margin guardrail]
  SH --> PL --> LLM[Qwen3-VL / template]
```
Details, leakage rules and API contracts: [docs/ARCHITECTURE_AND_DATAFLOW.md](docs/ARCHITECTURE_AND_DATAFLOW.md). Policy matrix and A/B design: [docs/GUARDRAIL_POLICY.md](docs/GUARDRAIL_POLICY.md).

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

## Results (synthetic data, 60k customers, out-of-time test split of 15k, RTX 3090)
Exact figures from the latest run (overall metrics plus every stage) are in the *End-to-end flow* section below.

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
