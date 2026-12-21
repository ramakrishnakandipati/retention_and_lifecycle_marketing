# Dynamic Win-Back & Next-Best-Action (NBA) Orchestration

GPU-accelerated multi-channel win-back for **dormant customers (9+ months inactive)**. For every decision the system chooses one arm of
**Channel × Offer Tier × Creative Theme × Send Window** (3 × 5 × 4 × 3 = 180 arms) **or the persistent No-Touch Holdout**, maximising a
margin- and fatigue-adjusted net reward while a deterministic guardrail layer enforces frequency caps, quiet hours, channel opt-ins, a fatigue
limit and a contribution-margin floor. A local `qwen3-vl-30b-a3b-instruct` model writes the creative and explains each decision.

| Layer | What it is |
|---|---|
| Policies (all PyTorch CUDA, CPU fallback) | Linear Thompson Sampling / LinUCB (batched `torch.linalg` Cholesky), Neural-TS (residual net + exact Bayesian last layer, bf16 AMP), Conservative Q-Learning for 14-day sequences |
| Nuisance models | GPU XGBoost (`device="cuda"`, `tree_method="hist"`): reward $\hat\mu(x,a)$, logging propensity $\hat\pi_0(a\mid x)$, conversion and opt-out classifiers |
| Evaluation | IPS / SNIPS / DM / Doubly-Robust OPE with user-clustered bootstrap CIs, closed-loop 14-day simulator rollouts, online regret, guardrail audit |
| Serving | Flask + flasgger (`/apidocs`), Pydantic validation, JSON audit log, **< 25 ms** decision SLA tracking |
| UI | 5-tab Streamlit workbench |
| Artifacts | Everything lands in a centrally managed, indexed `outputs/` tree (`src/utils/output_manager.py`) |

> **Everything below was measured by `python scripts/run_e2e.py` on one RTX 3090 against a *synthetic* simulator with a hidden ground truth.**
> The numbers show that the machinery works and how the policies compare in that world; they are not a forecast for a real customer base.

---

## Quick start

```bash
pip install -r requirements.txt
playwright install chromium            # only for screenshots / the browser test
cp .env.example .env                   # optional: OPENAI_BASE_URL, LLM_MODEL, ports

python scripts/run_e2e.py              # ~3.5 min on an RTX 3090: data -> train -> OPE -> plots -> latency -> LLM demo
python api/app.py                      # http://127.0.0.1:5057/apidocs
streamlit run ui/streamlit_app.py      # http://localhost:8501
python scripts/capture_screenshots.py  # 6 screenshots into outputs/screenshots/
pytest -q                              # 44 tests (unit, API, outputs validity, headless-browser)
```

The local LLM is optional: with the server offline every LLM feature falls back to a deterministic template (logged with `fallback: true`).
Note that a 30B model loaded in LM Studio occupies most of a 24 GB card; `run_e2e.py` therefore runs the GPU-heavy training *before* the first LLM call.

## Architecture

```mermaid
flowchart LR
  subgraph Data
    S[Synthetic simulator<br/>50k dormant users x 14 days] --> L[(Logged data<br/>stochastic logging policy + propensities)]
  end
  L --> M1[Linear-TS GPU] & M2[Neural-TS GPU] & M3[CQL GPU] & M4[GPU XGBoost<br/>mu_hat, pi0_hat]
  subgraph Decision service
    C[Customer context] --> F[Feature engineering] --> K[Action Masking Layer A_t]
    K --> P[Policy sample / argmax over A_t] --> E[eps-floor + propensity clip] --> O[Arm + masked reasons + latency]
    O --> Q[Qwen3-VL copy + diagnostics]
  end
  M1 & M2 & M3 --> P
  O -. delayed reward .-> FB[/api/v1/feedback<br/>rank-1 posterior update/] -. checkpoint .-> M1
  M4 & L --> OPE[SNIPS / DM / DR + bootstrap CI]
  M1 & M2 & M3 --> OPE
```

### Per-request flow (`src/pipeline/inference_engine.py`)

1. Request → context tensor (defaults documented in `InferenceEngine.to_ctx`).
2. **Mask**: boolean `[|A|]` allowed set + bitmask of violated rules per arm (opt-in, frequency cap, quiet hours / elapsed window, margin floor, fatigue streak). Holdout is always allowed.
3. **Sample**: one posterior draw $\tilde\theta$ (Linear/Neural-TS) or $\arg\max Q$ (CQL), argmax over allowed arms; with probability $\epsilon$ explore uniformly inside $\mathcal{A}_t$.
4. **Propensity**: $p=(1-\epsilon)\,\mathbb{P}_\pi(\text{chosen})+\epsilon/|\mathcal{A}_t|$ (32 Monte-Carlo draws), clipped below at 0.01.
5. Optional Qwen3-VL creative + executive explanation (off the latency-critical path, `include_copy` / `include_explanation`).

## Repository layout

```
configs/config.yaml          action space, guardrails, reward, GPU model + LLM hyper-parameters
src/utils/                   output_manager (outputs/ tree + manifest), gpu_utils, logging_utils, llm_client, config
src/data/                    action_space (z_a, 181-arm registry), synthetic_generator (simulator), feature_engineering (phi)
src/guardrails/              action_masking (vectorised A_t + reasons)
src/models/                  linear_thompson_gpu, neural_thompson_gpu, offline_cql_gpu, reward_propensity_gpu
src/evaluation/              ope_estimators, plots, feature_visualizer
src/pipeline/                train_pipeline (train + evaluate), inference_engine, policies
api/app.py                   Flask + Swagger         ui/streamlit_app.py   5-tab workbench
scripts/run_e2e.py, capture_screenshots.py           tests/  guardrails+math, api+artifacts, playwright
```

## `outputs/` guide

Created and indexed by `OutputManager` (`outputs/manifest.json`); the content is git-ignored, folders are kept with `.gitkeep`.

| Folder | Contents |
|---|---|
| `models/` | `linear_thompson_gpu.pt` ($L_t$, $B_t$, $\hat\theta_t$), `neural_thompson_gpu.pt`, `offline_cql_gpu.pt`, `xgb_reward_nuisance.json`, `xgb_propensity_model.json`, `feature_preprocessor.joblib` (+ auxiliary `xgb_conversion_model.json`, `xgb_optout_model.json`) |
| `plots/` (300 DPI) | cumulative regret, Neural-TS loss, CQL Bellman / conservative loss, OPE comparison with CIs, uplift-vs-opt-out Pareto, calibration |
| `feature_visualizations/` | dormancy & seasonality, fatigue decay, arm-allocation heatmap, guardrail funnel, TreeSHAP importance |
| `screenshots/` | Swagger UI with a live call + the 5 Streamlit tabs (Playwright, 1920 px wide) |
| `metrics/` | `training_history.jsonl`, `ope_evaluation_summary.json`, `policy_kpi_comparison.csv`, `guardrail_audit_stats.json`, `inference_latency_bench.json`, `sample_inference_demo.json` |
| `logs/` | `pipeline_execution.log`, `api_requests.jsonl`, `llm_generation.jsonl` |

## Results (50,000 users, 585k logged decisions, 6,000 held-out simulated customers)

### Closed-loop 14-day KPIs (`policy_kpi_comparison.csv`, common random numbers)

| Policy | Conv. rate | Net reward / user | Net margin / user | Incentive cost / user | Opt-out rate | Touches / user |
|---|---|---|---|---|---|---|
| No-Touch (holdout only) | 3.2% | 1.56 | 1.56 | 0.00 | 0.0% | 0.0 |
| Batch-and-Blast | 22.5% | **−6.65** | 4.96 | 6.35 | **22.4%** | 5.8 |
| Rule-Based Heuristic | 19.5% | 2.54 | 3.85 | 6.14 | 2.7% | 1.5 |
| **Linear-TS (GPU)** | 20.8% | **4.59** | 7.20 | 2.72 | 6.0% | 3.6 |
| **Neural-TS (GPU)** | **24.6%** | 3.60 | 7.19 | 4.44 | 7.9% | 3.8 |
| **Offline CQL (GPU)** | 22.4% | 2.93 | 5.21 | 6.14 | 4.3% | 2.1 |
| Random (guardrailed) | 18.4% | 0.76 | 5.36 | 3.55 | 9.4% | 4.2 |
| Myopic oracle (upper bound) | 33.3% | 7.86 | 10.10 | 5.88 | 5.7% | 3.5 |

Reading it against the brief's targets (conversion lift +10–20%, opt-out −30%), relative to Batch-and-Blast:

* **Opt-out: −65% to −81%** for the three learned policies (target −30%: met, because Batch-and-Blast ignores caps and fatigue).
* **Conversion: Neural-TS +9.5%** (just under the +10% bottom of the range), Linear-TS −7.2%, CQL −0.4%. Versus the rule-based heuristic the learned policies reach +7% (Linear-TS), **+26% (Neural-TS)** and +15% (CQL). The learned policies mostly win on *net reward*, not on raw conversions: Batch-and-Blast converts about as many customers but burns 22% of them and loses money after opt-out costs.
* **Holdout is a strong baseline** (net reward 1.56 beats Blast and Random and is within one point of the heuristic): in this world most touches do not pay for the opt-out risk, which is exactly what the No-Touch arm and the margin/fatigue guardrails are for.
* There is real headroom to the oracle (7.86); with ~1% conversion per decision, rewards are sparse and the learners recover 37–58% of it (CQL 2.93, Neural-TS 3.60, Linear-TS 4.59 of 7.86).
* Neural-TS did **not** beat Linear-TS on net reward; flexible models overfit the sparse reward (we shortened training to 8 epochs for this reason).

### Off-policy evaluation (`ope_evaluation_summary.json`, 60k held-out decisions, user-clustered bootstrap)

Per-decision expected net reward; the last column is the simulator ground truth.

| Policy | IPS | SNIPS | DM | **DR** | Truth |
|---|---|---|---|---|---|
| Logging policy π₀ | 0.127 | 0.127 | 0.201 | 0.128 | 0.127 |
| Rule-Based Heuristic | 0.136 | 0.137 | 0.249 | 0.149 | 0.161 |
| Linear-TS | 0.235 | 0.275 | 0.585 | 0.518 | 0.526 |
| Neural-TS | 0.328 | 0.385 | 0.561 | 0.517 | 0.409 |
| Offline CQL | 0.258 | 0.263 | 0.301 | 0.283 | 0.230 |
| Random (guardrailed) | 0.043 | 0.043 | 0.130 | 0.041 | 0.042 |

DR tracks the truth for the heuristic, Linear-TS and random policies; DM is biased upwards (the XGBoost reward model over-estimates arms the data barely covers); IPS/SNIPS are unbiased but noisy when the target policy concentrates mass (effective sample size 9.7k–18k of 60k). DR **over-estimates Neural-TS (0.517 vs 0.409) and CQL (0.283 vs 0.230)**; the CIs in `ope_policy_comparison_ci.png` are wide for these policies. OPE ranks policies correctly at the top (Linear-TS/Neural-TS ≫ heuristic ≫ random) but should be read with its CI. OPE measures one-step value; CQL's sequential benefit is only visible in the rollouts above.

### Guardrails (`guardrail_audit_stats.json`)

Rejection rate per (context, touch arm) pair: quiet hours/elapsed window 60%, frequency cap 43%, opt-in 34%, fatigue streak 19%, margin floor 11%. On average 18.8 of 180 touch arms survive; 53% of contexts allow *only* the holdout. The learned policies' **violation rate is 0.0%**; the rule-based heuristic without the masking layer would violate a rule in 24% of decisions (13.7% margin floor, 12.5% quiet hours, 9.2% opt-in).

### Decision latency (`inference_latency_bench.json`, ms, single request, 300 calls)

| Policy | GPU P50 / P95 / P99 | CPU P50 / P95 / P99 |
|---|---|---|
| Linear-TS | 3.3 / 4.5 / 4.7 | 1.6 / 3.1 / 3.5 |
| Neural-TS | 5.9 / 8.7 / 13.0 | 3.5 / 6.0 / 6.5 |
| CQL | 3.0 / 4.4 / 5.3 | 1.0 / 2.2 / 2.3 |

All policies meet the 25 ms SLA at P99. For **single-customer** requests this small the CPU is actually faster (kernel-launch and sync overhead); the GPU pays off for batch work (training in seconds, 6,000-customer × 14-day rollouts, 60k × 181 OPE matrices).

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

## Mathematics (summary; full derivations in `MATHEMATICAL_FORMULATION.md`)

Factored representation: $\phi(\mathbf{x}_t,a)=[\mathbf{x}_t\,|\,\mathbf{z}_a\,|\,\mathrm{vec}(\mathbf{x}_t\otimes\mathbf{z}_{\mathrm{channel}(a)})]\in\mathbb{R}^{92}$, with $a=0$ the holdout.

Reward:
$$R_t=\mathbb{I}(\text{Convert}_t)\big(M_t-C_{\text{offer}}(a_t)-C_{\text{channel}}(a_t)\big)-\lambda_{\text{unsub}}\mathbb{I}(\text{OptOut}_t)\widehat{\text{pLTV}}_t+\gamma_{\text{engage}}\mathbb{I}(\text{Click}_t\wedge\neg\text{Convert}_t)$$

Masking and propensity:
$$\mathcal{A}_t=\{a\mid\text{Cap}=1\wedge\text{OptIn}=1\wedge\text{QuietHrs}=1\wedge\mathbb{E}[M_t-C_{\text{offer}}(a)\mid\mathbf{x}_t]\ge\tau_{\text{margin}}\}\cup\{a_{\text{holdout}}\},\quad
p(a_t|\mathbf{x}_t)=(1-\epsilon)\mathbb{P}_\pi(a_t=\arg\max_{\mathcal{A}_t}\tilde r_{t,a})+\tfrac{\epsilon}{|\mathcal{A}_t|}$$

Linear TS: $\mathbf{B}_t=\lambda\mathbf{I}+\sum_{s<t}\phi_s\phi_s^\top$, $\hat\theta_t=\mathbf{B}_t^{-1}\sum_{s<t}\phi_sR_s$, $\tilde\theta_t=\hat\theta_t+v\mathbf{L}_t^{-\top}\boldsymbol\xi$ with $\mathbf{B}_t=\mathbf{L}_t\mathbf{L}_t^\top$.

Neural TS: backbone $h_\psi(\mathbf{x},\mathbf{z}_a)\in\mathbb{R}^m$ with exact Bayesian linear posterior $(\mathbf{B}_{\text{last}},\hat\theta_{\text{last}})$ on $[h_\psi;1]$.

CQL:
$$\min_\theta\ \alpha\Big(\mathbb{E}_{s}\big[\log\!\!\sum_{a\in\mathcal{A}(s)}\!e^{Q_\theta(s,a)}\big]-\mathbb{E}_{(s,a)}[Q_\theta(s,a)]\Big)+\tfrac12\mathbb{E}\big[(Q_\theta(s,a)-\mathcal{B}^\pi Q_{\bar\theta}(s,a))^2\big]$$

OPE: $\hat V_{\text{SNIPS}}=\frac{\sum_iw_iR_i}{\sum_iw_i}$, $w_i=\min(c_{\max},\pi_e/\pi_0)$; $\hat V_{\text{DR}}=\frac1N\sum_i\big[\sum_a\pi_e(a|\mathbf{x}_i)\hat\mu(\mathbf{x}_i,a)+w_i(R_i-\hat\mu(\mathbf{x}_i,a_i))\big]$.

## Design notes and limitations

* **Simulator, not production data.** `synthetic_generator.py` contains the hidden response model (seasonality, fatigue decay, price elasticity, channel/theme/window effects, opt-outs). A conversion's `delay_days` is recorded for attribution but does not postpone the trajectory's termination. Constants (e.g. $\lambda_{\text{unsub}}=0.15$, 1% base conversion) were chosen so touches are sometimes, but not always, worth sending.
* **Rewards are sparse**; the simple Linear-TS is the strongest policy by net reward, Neural-TS by conversions. Online cold-start regret curves are still near-linear after 30k decisions (see `MATHEMATICAL_FORMULATION.md` §8).
* **OPE scope**: per-decision value on the logged state distribution, user-clustered CIs; DR is biased when the reward model is poor on weakly covered arms (visible for Neural-TS and CQL).
* **Feedback checkpoints overwrite `outputs/models/*.pt`**; the API tests snapshot and restore them. `run_e2e.py` itself sends two feedback events at the end, so the saved posteriors carry 2 online updates beyond the offline fit.
* Quiet hours: a send window is blocked if it overlaps the channel's quiet hours *or* has already ended at the customer's local hour.
