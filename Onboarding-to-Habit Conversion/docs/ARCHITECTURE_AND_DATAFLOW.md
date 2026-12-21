# Architecture and Dataflow

Key math (full derivations in [MATHEMATICAL_FORMULATION.md](MATHEMATICAL_FORMULATION.md)):
$\mathcal W_{obs}=[T_0,T_0+48\text{h}]$, $\mathcal W_{target}=(T_0+48\text{h},T_0+60\text{d}]$, $Y_i=\mathbb I(\exists\,o_{i,2}\in\mathcal W_{target})$;
$\hat P_{uv}=\frac{N_{uv}+\alpha}{\sum_w(N_{uw}+\alpha)}$; $\mathrm{Attn}=\mathrm{softmax}(QK^\top/\sqrt{d_k}+M)V$; $\hat p_i=\sigma(af(\mathbf x_i)+b)$;
$\mathrm{ECE}=\sum_b\frac{|B_b|}{N}|\mathrm{acc}-\mathrm{conf}|$; $f=\phi_0+\sum_j\phi_j$, $\Phi^{friction}_i=\sum_{j\in\mathcal F}\max(0,-\phi_{i,j})$;
$\mathbb E[\Delta CM_i(a)]=(\hat p_i(a)-\hat p_i(0))\,m_i\,\mathrm{pLTV}_i-c_{inc}(a)-c_{chan}(a)$.

## Pipeline

```mermaid
flowchart LR
  G[Synthetic generator<br/>orders, 7d clickstream, friction] --> C[apply_obs_cutoff<br/>T0+48h]
  C --> A[assert_no_leakage]
  G --> Y[build_target<br/>T0+48h .. T0+60d]
  A --> T[tabular + friction features]
  A --> S[token sequences]
  S --> M[GPU Markov LL 1st/2nd]
  S --> E[SASRec GPU bf16<br/>z_seq 32-d]
  T --> X[x = tab, friction, z_seq, Markov]
  M --> X
  E --> X
  X --> B[XGBoost CUDA hist + Platt/Isotonic]
  Y --> B
  B --> P[calibrated p]
  B --> H[TreeSHAP phi, friction index]
  P --> R[Propensity x Friction router + margin guardrail]
  H --> R
  R --> L[Qwen3-VL journey / template fallback]
  R --> O[uplift_simulator: lift, net CM, subsidy saved, A/B n]
```

## Leakage prevention rules
1. All features derive from `apply_obs_cutoff` output: events with `hours_since_t0 > 48` are dropped, app installs after 48h are set to missing, only the first order is a feature source.
2. The label is built by `build_target` from later orders in $(48\text{h},60\text{d}]$; orders inside the window or after day 60 do not count.
3. Split is out-of-time on $T_0$: train < calibration < test. The SASRec encoder and Markov tables are fit on train only; the encoder never sees $Y$. Early stopping uses the last 12% of the train cohort; the calibrator uses the calibration cohort.
4. Serving applies the same cutoff (`Predictor._frames`), so late events in a request are ignored.
5. Enforced by tests: `test_leakage_and_features.py` (cutoff, invariance of features to injected future events, target window, split order, serving guard).

## GPU notes
XGBoost: `tree_method="hist", device="cuda"`. All GPU inference runs on one dedicated worker thread (`src/inference.py::_Worker`) because a CUDA XGBoost booster used from a different thread than the one that created it crashes the process (observed under Streamlit/Flask). `torch.compile` is applied only when Triton is installed (skipped on this Windows setup).

## API contracts (`api/app.py`, Swagger at `/apidocs`)
| Endpoint | Request | Response |
|---|---|---|
| `GET /api/v1/health` | - | `status`, `gpu` (name, VRAM, cc), `models` (version, backend), `llm` (online, model_loaded) |
| `POST /api/v1/predict` | `PredictRequest` (domain, first-order attrs, friction, `events[]`, `with_message`) | `propensity_60d`, `markov_ll_1st/2nd`, `friction_index`, `drivers{positive,negative}`, `guardrail_cohort`, `action`, `expected_net_cm`, optional `message{text,source}` |
| `POST /api/v1/predict/batch` | `{customers:[PredictRequest]}` (<=20000) | `summary` (action/cohort counts, deciles, total net CM, ms) + `results[]` |
| `POST /api/v1/generate-journey` | `{domain, positive_drivers[], negative_drivers[]}` | `text`, `source` (`llm`/`template`), `steps[]` on fallback |
| `GET /api/v1/metrics` | - | evaluation report, policy report, leakage audit, calibration bins, decile lift, ROI grid |

Errors: JSON `{error:{code,message,details},request_id}`; 422 validation, 400 bad JSON/unknown action, 404, 500. Every response has `X-Latency-ms` and `X-Request-Id`.
