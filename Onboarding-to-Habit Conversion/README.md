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
| 0.764 (0.760 / 0.758) | 0.553 | 0.161 | 0.009 | 2.49x | 57% | 5.7% (assumed effects) | $41,596 | +2,586 | $11,160 |

Pipeline runtime 32s on NVIDIA GeForce RTX 3090.

### Four worked customers (same four are traced through every stage)
| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Customer id |131|4422|52719|52615|
| Calibrated 60d propensity |23.0%|79.2%|5.1%|70.0%|
| Action |Low_Cost_Cadence|Suppress_Discount|Low_Cost_Cadence|Low_Cost_Cadence|
| Actual outcome |no repeat|repeated|no repeat|repeated|

### Stage 1: data
60,000 customers (E 35,835 / H 24,165), 86,151 orders, 2,745,510 raw events; repeat rate E 30.1% / H 22.1%.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| First-order value |26|18|216|245|
| Categories |2|2|1|3|
| Discount |12%|0%|12%|18%|
| Delay vs promise (h) |+27.46|+0.75|+1.45|-0.10|
| Issue reported |0|0|1|0|
| Raw events (7d) |48|48|48|48|

### Stage 2: T0+48h cutoff and target
1,021,353 of 2,745,510 events kept (1,724,157 dropped), max kept hour 48.0, 5,565 post-cutoff app installs hidden, target equals generator ground truth in 100.0%; split {'train': 36000, 'calib': 9000, 'test': 15000}.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Events kept / dropped |17 / 31|35 / 13|10 / 38|21 / 27|
| Install visible |False|True|False|True|
| Later orders (day) |[76.0]|[25.1]|none|[30.9]|
| Target Y |0|1|0|1|

### Stage 3: features
23 tabular/friction features, 57 model columns; mean 17.0 events in 48h, 36.8% installed the app within 48h, 39% late, 11% reported an issue.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| category_breadth |2.0|2.0|1.0|3.0|
| app_installed_48h |0.0|1.0|0.0|1.0|
| n_events_48h |17.0|35.0|10.0|21.0|
| browse_depth |4.0|5.0|1.0|11.0|
| sla_delta_hours |27.465|0.754|1.446|-0.097|
| support_contacts_48h |0.0|1.0|8.0|1.0|

### Stage 4: Markov path likelihood
Train mean log-likelihood 1st/2nd order -2.363 / -2.212; AUC alone 0.393 / 0.407 (below 0.5: inverse signal).

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| LL 1st-order |-2.533|-2.453|-1.193|-2.658|
| LL 2nd-order |-2.392|-2.356|-0.829|-2.345|
| vs train mean |-0.171|-0.090|+1.170|-0.296|

### Stage 5: SASRec sequence tower
19,476 parameters, 8 epochs, next-action CE 3.17 to 2.25, next-action accuracy 25.4% on test; 32-d embedding.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| ||z_seq|| |4.82|5.01|6.05|5.19|

### Stage 6: GPU XGBoost + calibration (platt)
ROC-AUC 0.764, PR-AUC 0.553, Brier 0.161, ECE 0.0088 (raw 0.0108), 73 boosting rounds; tabular-only AUC 0.765 vs hybrid 0.764.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Margin f(x) |-1.24|+1.21|-2.88|+0.74|
| p raw |22.5%|77.1%|5.3%|67.7%|
| p calibrated |23.0%|79.2%|5.1%|70.0%|

### Stage 7: TreeSHAP
Additivity max error 1.7e-06; friction index p50 / p90 = 0.013 / 0.229; top global driver: Affinity actions (cart/wishlist/loyalty...).

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Friction index |0.383|0.001|0.533|0.000|
| Affinity index |0.227|2.018|0.037|1.592|
| Top positive |Discount depth on first order (+0.20)<br>Category breadth (+0.05)|Affinity actions (cart/wishlist/loyalty...) (+1.39)<br>Discount depth on first order (+0.26)|Discount depth on first order (+0.41)<br>Behavioural embedding dim 11 (+0.02)|Affinity actions (cart/wishlist/loyalty...) (+0.89)<br>Category breadth (+0.38)|
| Top negative |Delay (normalised) (-0.28)<br>Behavioural embedding dim 10 (-0.08)|Behavioural embedding dim 25 (-0.05)<br>First-order value (-0.03)|Affinity actions (cart/wishlist/loyalty...) (-0.73)<br>Category breadth (-0.22)|Behavioural embedding dim 30 (-0.03)<br>Behavioural embedding dim 8 (-0.02)|

### Stage 8: policy with margin guardrail
Repeat lift 5.7% (blanket 12.0%), net CM $41,596 (blanket $39,010), subsidy saved $11,160, 43% guardrail fallbacks, A/B size 12,879 per arm. Action mix: Low_Cost_Cadence 43%, No_Action 0%, Replenishment_Nudge 27%, Service_Recovery 11%, Suppress_Discount 19%.

| |E-com at-risk|E-com habit-prone|Hotel at-risk|Hotel habit-prone|
|---|---|---|---|---|
| Quadrant |low_p_high_f|high_p_low_f|low_p_high_f|high_p_low_f|
| Matrix action |Service_Recovery|Suppress_Discount|Service_Recovery|Suppress_Discount|
| Final action |Low_Cost_Cadence|Suppress_Discount|Low_Cost_Cadence|Low_Cost_Cadence|
| E[dCM] $ |0.35|3.73|0.60|18.50|

### Stage 9: Qwen3-VL message (4 from LLM, 0 template fallbacks)
- **E-com at-risk**: Hi Alex, we noticed you’ve been exploring a variety of categories—great choice! To make your next purchase even smoother, we’ll send you timely updates with exclusive deals tailored to your interests. No delays, just relevant offers.
- **E-com habit-prone**: Hi Alex, we noticed you’ve been exploring great deals—though we’re holding off on discounts for now to keep things fair across all customers. We’ll let you know when something special is just for you.
- **Hotel at-risk**: Hi Alex, we noticed you’ve been exploring a variety of stays—let’s help you find your perfect match. We’ll send gentle reminders with curated options and exclusive first-order savings to make booking feel effortless.
- **Hotel habit-prone**: Hi Alex, we noticed you’ve been exploring our offerings—welcome! To make your experience smoother, we’re streamlining access to your favorites and ensuring quick checkout. We’ll also keep an eye out for new arrivals in categories you love. Ready when you are.

### Streamlit screenshots

![01_overview_math](outputs/screenshots/01_overview_math.png)
![02_data_leakage](outputs/screenshots/02_data_leakage.png)
![03_model_diagnostics](outputs/screenshots/03_model_diagnostics.png)
![04_customer_simulator](outputs/screenshots/04_customer_simulator.png)
![05_policy_roi](outputs/screenshots/05_policy_roi.png)
![06_end_to_end_flow_1](outputs/screenshots/06_end_to_end_flow_1.png)
![06_end_to_end_flow_2](outputs/screenshots/06_end_to_end_flow_2.png)
![06_end_to_end_flow_3](outputs/screenshots/06_end_to_end_flow_3.png)
<!-- FLOW:END -->

## Layout
`run_end_to_end.py` orchestrator · `configs/config.yaml` · `src/{utils,data,features,models,policy,evaluation}` · `src/inference.py` shared serving layer (single GPU worker thread) · `api/app.py` Flask + Flasgger · `app/streamlit_app.py` 6-tab workbench · `scripts/` (screenshots, README flow) · `tests/` · `outputs/` generated artifacts (models, metrics, plots, logs).
