# Retention and Lifecycle Marketing

Four GPU-accelerated, self-contained projects, each covering one decision in the customer lifecycle: getting the second order, preventing churn, deciding who gets a discount, and winning back dormant customers.

Each has its own code, API, Streamlit workbench, tests, presentation deck and detailed README. This page is the high-level overview.

> **All results come from synthetic data.** They show that each method works inside its own simulator. They are not forecasts for a real business, and figures from different projects are not comparable with each other.

## The four projects at a glance

| Lifecycle stage | Project | Question it answers | Core method | Headline result (simulated) |
|---|---|---|---|---|
| Activation | [Onboarding-to-Habit Conversion](Onboarding-to-Habit%20Conversion/README.md) | Will a first-time customer order again within 60 days, and what should we do? | SASRec + XGBoost, TreeSHAP, guardrail router | ROC-AUC 0.764, top-decile lift 2.48x |
| Pre-churn | [Proactive Churn Prevention](Pre-Churn_Proactive-Churn-Prevention/README.md) | *When* will churn risk rise, and is saving the customer profitable? | Survival models (Cox, RSF, XGBoost, DeepSurv, DeepHit) | 56% less promo spend than the naive rule |
| Retention offers | [Margin-Aware Retention Offers](Margin-Aware-Retention-Offers_via_Uplift-Modeling-CATE/README.md) | Who should receive a discount at all? | Causal uplift modeling (CATE) | +$0.95 net margin per customer, against -$7.31 for a blanket discount |
| Win-back | [Dynamic Win-Back and Next-Best-Action](Dynamic-Win-Back_and_Next-Best-Action/README.md) | Should we contact a dormant customer, and with what? | Thompson sampling bandits, offline RL (CQL) | Net reward per user 4.60, against -6.65 for batch-and-blast |

```mermaid
flowchart LR
  A["First order"] --> B["1. Onboarding-to-Habit<br/>drive the second order"]
  B --> C["2. Churn prevention<br/>act before risk peaks"]
  C --> D["3. Margin-aware offers<br/>discount only where it pays"]
  D --> E["4. Win-back and NBA<br/>re-engage dormant customers"]
```

The diagram shows where each project sits in the lifecycle. The projects do not pass data or models to each other.

**Shared design ideas**
- Economic guardrails decide whether to act. Model scores alone do not trigger an offer or a message.
- A local LLM (`qwen3-vl-30b-a3b-instruct`, OpenAI-compatible server) is optional. It writes copy and explanations, never makes the decision, and falls back to templates when offline.
- Every project provides a Flask API with Swagger, a Streamlit workbench, pytest and Playwright checks, and a PowerPoint deck.

---

## 1. Onboarding-to-Habit Conversion

**Folder:** [`Onboarding-to-Habit Conversion/`](Onboarding-to-Habit%20Conversion/)

Predicts whether a first-time e-commerce or hospitality customer places a second order within 60 days, using only the first 48 hours of behaviour.

- **Data:** 60,000 synthetic customers with an out-of-time split and leakage checks.
- **Models:** Markov path baseline, SASRec sequence encoder, XGBoost hybrid scorer with Platt calibration.
- **Decision:** a propensity x friction router with four quadrants, then a margin guardrail; TreeSHAP explains each customer.
- **Results:** ROC-AUC 0.764; the guarded policy earns $41,586 net contribution margin, $2,394 more than the best blanket policy.
- **Caveats:** logistic regression (0.767) matches the hybrid, and the sequence tower adds no measurable AUC on this data. Per-action lifts are assumptions.

**Read more:** [README](Onboarding-to-Habit%20Conversion/README.md) · [Architecture and data flow](Onboarding-to-Habit%20Conversion/docs/ARCHITECTURE_AND_DATAFLOW.md) · [Guardrail policy](Onboarding-to-Habit%20Conversion/docs/GUARDRAIL_POLICY.md) · [Math](Onboarding-to-Habit%20Conversion/docs/MATHEMATICAL_FORMULATION.md)

## 2. Proactive Churn Prevention (Time-to-Event)

**Folder:** [`Pre-Churn_Proactive-Churn-Prevention/`](Pre-Churn_Proactive-Churn-Prevention/)

Models *when* hotel loyalty and subscription retail customers are likely to churn, then acts only if saving them is profitable.

- **Data:** 50,000 synthetic right-censored episodes (32% censored).
- **Models:** six survival model families plus a calibrated ensemble; XGBoost-Cox is served.
- **Decision:** trigger rule and net-margin test, giving four groups: Proactive Save, Sure Thing, Watchlist and Lost Cause.
- **Results:** Uno C-index 0.721; $24,454 realised net margin against $8,800 for the naive rule, with 56% less spend.
- **Caveats:** the models are nearly tied on ranking, and the naive rule has a higher lift per treated customer.

**Read more:** [README](Pre-Churn_Proactive-Churn-Prevention/README.md) · [Architecture](Pre-Churn_Proactive-Churn-Prevention/docs/ARCHITECTURE.md) · [API reference](Pre-Churn_Proactive-Churn-Prevention/docs/API_REFERENCE.md) · [Math](Pre-Churn_Proactive-Churn-Prevention/docs/MATHEMATICAL_FORMULATION.md)

## 3. Margin-Aware Retention Offers (Uplift / CATE)

**Folder:** [`Margin-Aware-Retention-Offers_via_Uplift-Modeling-CATE/`](Margin-Aware-Retention-Offers_via_Uplift-Modeling-CATE/)

Estimates how a discount changes each customer's net margin, so that discounts are not wasted on people who would have renewed anyway.

- **Data:** 50,000 synthetic customers, 80% observational (confounded) and 20% randomised trial.
- **Models:** DragonNet (served), TARNet, X-Learner, DR-Learner, CausalForestDML.
- **Decision:** offer only if the margin effect is positive, its lower confidence bound holds and the margin floor is met; a 5% ghost holdout keeps measurement possible.
- **Results:** 16% of customers receive an offer; +$0.95 net margin per customer against -$7.31 for a blanket 20% discount.
- **Caveats:** differences between the five models are mostly within noise, and discount depths other than 20% rest on an assumption.

**Read more:** [README](Margin-Aware-Retention-Offers_via_Uplift-Modeling-CATE/README.md)

## 4. Dynamic Win-Back and Next-Best-Action

**Folder:** [`Dynamic-Win-Back_and_Next-Best-Action/`](Dynamic-Win-Back_and_Next-Best-Action/)

For customers inactive for 9+ months, chooses one of 180 channel, offer, theme and send-window combinations, or no contact.

- **Data:** 50,000 simulated dormant customers over 14 days.
- **Models:** Linear Thompson sampling, Neural Thompson sampling, offline CQL, XGBoost nuisance models.
- **Decision:** frequency caps, quiet hours, opt-ins, fatigue and margin floor mask illegal actions before the policy chooses.
- **Results:** Linear-TS has the best net reward (4.60); learned policies cut opt-outs by 65% to 81% with no guardrail violations.
- **Caveats:** conversion lift misses the +10% target (best is Neural-TS at +9.5%), and off-policy evaluation over-estimates Neural-TS and CQL.

**Read more:** [README](Dynamic-Win-Back_and_Next-Best-Action/README.md) · [Math](Dynamic-Win-Back_and_Next-Best-Action/MATHEMATICAL_FORMULATION.md)

---

## Running a project

Run commands from inside the project's folder. Each README covers setup (install a CUDA build of PyTorch for GPU use) and options.

| Project | Install | Full pipeline | API port | UI port |
|---|---|---|---|---|
| Onboarding-to-Habit | `pip install -e .[viz,test]` | `python run_end_to_end.py` | 5000 | 8501 |
| Churn Prevention | `pip install -r requirements.txt` | `bash run_e2e.sh` | 5000 | 8501 |
| Margin-Aware Offers | `pip install -r requirements.txt` | `./run_e2e.sh` or `.\run_e2e.ps1` | 5055 | 8611 |
| Win-Back and NBA | `pip install -r requirements.txt` | `python scripts/run_e2e.py` | 5057 | 8501 |

Some ports are shared, so change them if you run more than one project at a time.

## Presentations

| Project | Deck |
|---|---|
| Onboarding-to-Habit | [Onboarding_to_Habit_End_to_End.pptx](Onboarding-to-Habit%20Conversion/presentation/Onboarding_to_Habit_End_to_End.pptx) |
| Churn Prevention | [Proactive_Churn_Prevention_Survival_Modeling.pptx](Pre-Churn_Proactive-Churn-Prevention/presentation/Proactive_Churn_Prevention_Survival_Modeling.pptx) |
| Margin-Aware Offers | [Margin_Aware_Retention_Offers_End_to_End.pptx](Margin-Aware-Retention-Offers_via_Uplift-Modeling-CATE/presentation/Margin_Aware_Retention_Offers_End_to_End.pptx) |
| Win-Back and NBA | [Dynamic_WinBack_NBA_End_to_End.pptx](Dynamic-Win-Back_and_Next-Best-Action/presentation/Dynamic_WinBack_NBA_End_to_End.pptx) |
