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
streamlit run app/streamlit_app.py   # workbench on :8501
```
Other LLM servers (vLLM, llama.cpp, Ollama, SGLang): set `LLM_BASE_URL` / `LLM_MODEL_NAME`; the client appends `/v1` if absent.

## Results (synthetic data, 60k customers, out-of-time test split of 15k, RTX 3090)
| Metric | Value |
|---|---|
| ROC-AUC / PR-AUC (base rate 0.27) | about 0.76 / 0.54 |
| ECE (Platt) / raw GBDT ECE | about 0.010 / 0.004 |
| Top-decile lift | about 2.5x |
| Simulated policy repeat lift | about +5% (assumed effects) |

Honest notes:
- **Two-tower ablation:** on this synthetic data the SASRec tower adds **no measurable AUC** over tabular features alone (tabular-only about 0.764 vs hybrid about 0.762), and the Markov typicality score alone has AUC below 0.5 (inverse relation). The sequence signal in the generator is mostly captured by event-count features. Expect different behaviour on real clickstreams; the ablation is reported in the UI (Tab 3).
- **Calibration:** XGBoost log-loss output is already well calibrated here, so Platt/isotonic do not improve ECE; they are kept as the contract and for drifted cohorts.
- **Policy lift is simulated.** The data has no counterfactual, so per-action lifts and costs in `configs/config.yaml` are assumptions. The +8-14% KPI target is not demonstrated by this repo; validate with the holdout A/B (Tab 5 sizing calculator). Default policy gives about +5% versus +12% for a blanket nudge, but with higher net contribution margin and about $12k of subsidy avoided on the 15k test customers.
- `torch.compile` is skipped when Triton is unavailable (e.g. native Windows).

## Layout
`run_end_to_end.py` orchestrator · `configs/config.yaml` · `src/{utils,data,features,models,policy,evaluation}` · `src/inference.py` shared serving layer (single GPU worker thread) · `api/app.py` Flask + Flasgger · `app/streamlit_app.py` 5-tab workbench · `tests/` · `outputs/` generated artifacts (models, metrics, plots, logs).
