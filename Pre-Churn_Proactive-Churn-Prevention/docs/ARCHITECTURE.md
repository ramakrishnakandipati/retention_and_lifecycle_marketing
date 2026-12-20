# Architecture

Key equations: $S(t\mid\mathbf x)=\exp(-\int_0^t h(u\mid\mathbf x)du)$ and the guardrail $\Delta\hat S\cdot\widehat{pLTV}>C_{inc}+\hat S\,C_{cann}$ (see `MATHEMATICAL_FORMULATION.md`).

## Data flow
```mermaid
flowchart LR
  G[synthetic_generator<br/>50k right-censored episodes] --> F[survival_features<br/>IPT, email, app slope, dormancy]
  LLM[(Local LLM<br/>qwen3-vl-30b-a3b)] -. ticket sentiment .-> F
  F --> P[FeaturePreprocessor<br/>train-fit z-score]
  P --> M1[Cox PH]
  P --> M2[RSF]
  P --> M3[XGBoost GPU<br/>Cox / AFT]
  P --> M4[DeepSurv / DeepHit<br/>CUDA + AMP]
  M1 & M2 & M3 & M4 --> E[IPCW ensemble + gamma calibration]
  E --> R[(outputs/models + registry.json)]
  R --> S[SurvivalService]
  S --> API[Flask + Flasgger :5000]
  S --> UI[Streamlit :8501]
```

## Training & evaluation
```mermaid
sequenceDiagram
  participant CLI as train_and_evaluate
  participant D as Data/Features
  participant M as Models
  participant X as Metrics
  participant O as outputs/
  CLI->>D: generate(n, seed) -> 70/15/15 stratified split
  D->>M: fit on train (early stop on val C-index)
  M->>X: S(t|x) grid, risk scores on test
  X->>O: C-index (Harrell/Uno), AUC(t), IBS, calibration
  CLI->>M: ensemble weights ~ 1/IBS_val^2, gamma by val IBS
  CLI->>O: guardrail simulation, Pareto frontier, plots, registry
```

## Inference & decision
```mermaid
flowchart TD
  Req[Customer payload] --> V[pydantic validation]
  V --> Feat[featurize + LLM/lexicon sentiment]
  Feat --> Surv[S t x , h t x]
  Surv --> Q{S >= 0.80?}
  Q -- yes --> ST[SURE_THING: suppress promo]
  Q -- no --> LC{S < 0.25 and unprofitable?}
  LC -- yes --> L[LOST_CAUSE: block subsidy]
  LC -- no --> T{S < tau and dh/dt > 0 and net margin > 0?}
  T -- yes --> PS[PROACTIVE_SAVE: cheapest-best offer + LLM copy]
  T -- no --> W[WATCHLIST: re-score daily]
```

## Guardrail policy evaluation
```mermaid
flowchart LR
  Dec[decide] --> Sim[simulate_policy]
  GT[(true counterfactual S t,do a)] --> Sim
  Sim --> K[tenure lift, spend, realised margin]
  Naive[naive: 1-S30 > threshold, blanket discount] --> K
  K --> Pareto[Pareto frontier]
```

## Fallbacks
- **CUDA missing** -> PyTorch/XGBoost run on CPU; status in `/health` and logs.
- **LLM offline** -> lexicon sentiment, templated copy, templated narrative (`source: "fallback"`).
- **RAPIDS/cuDF** is not required; GPU work uses PyTorch tensors and XGBoost-CUDA, classical models use lifelines/scikit-survival on CPU.
