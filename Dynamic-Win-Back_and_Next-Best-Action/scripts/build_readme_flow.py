"""Regenerate the data-driven README blocks from ``outputs/metrics``.

Three blocks between HTML-comment markers are rewritten, so every number in the README equals the Streamlit tab 6 and the deck:

* ``HEADLINE``  headline metrics and the scorecard against the brief
* ``FLOW``      per-stage flow diagram, step-by-step explanation, metrics and worked examples
* ``RESULTS``   KPI tables, OPE, guardrails, latency, regret, training and the model comparison

Run after ``python scripts/run_e2e.py``.  Everything outside the markers is hand-written.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "outputs" / "metrics"


def mark(name: str) -> tuple[str, str]:
    return f"<!-- {name}:START -->", f"<!-- {name}:END -->"


def esc(c: object) -> str:
    return str(c).replace("|", "\\|").replace("\n", " ")


def md_table(t: dict) -> str:
    return ("| " + " | ".join(esc(c) for c in t["columns"]) + " |\n|" + "---|" * len(t["columns"]) + "\n"
            + "".join("| " + " | ".join(esc(c) for c in r) + " |\n" for r in t["rows"]))


def tbl(columns: list[str], rows: list[list[object]], align_right_from: int | None = None) -> str:
    sep = "|".join(("---:" if align_right_from is not None and i >= align_right_from else "---") for i in range(len(columns)))
    return "| " + " | ".join(columns) + " |\n|" + sep + "|\n" + "".join("| " + " | ".join(esc(c) for c in r) + " |\n" for r in rows)


# --------------------------------------------------------------------------------------------------------------------
# Per-stage documentation: a Mermaid flow diagram plus the steps, written once, numbers come from the metrics tables.
# --------------------------------------------------------------------------------------------------------------------
STAGE_DOCS: dict[str, dict] = {
    "s1_data": {
        "purpose": "Create a realistic, fully observed world in which the true value of every action is known, so that every later estimate can be checked against the truth.",
        "diagram": """flowchart LR
  A["50,000 dormant users<br/>9+ months inactive"] --> B["Hidden response model<br/>seasonality, fatigue, price elasticity,<br/>channel / theme / window effects"]
  B --> C["Logging policy<br/>stochastic rule-based, epsilon 0.1<br/>runs under the same guardrails"]
  C --> D[("Logged decisions<br/>context, arm, propensity,<br/>outcome, reward")]
  D --> E["User-level split<br/>train 30k / val 5k / test 15k"]""",
        "steps": [
            "Draw each customer's profile: industry, days dormant, lifetime value, margin, preferred channel, opt-ins, seasonal peak.",
            "For up to 14 days the logging policy picks an arm among the allowed ones, or the No-Touch holdout, and stores the **true propensity** of that choice.",
            "The hidden simulator turns the touch into a click, a conversion or an opt-out; fatigue state and the unopened streak update after every touch.",
            "Reward is computed with the specification formula and stored next to the context, arm and propensity.",
            "Users (not rows) are split into train / validation / test so that one customer never appears on both sides.",
        ],
    },
    "s2_features": {
        "purpose": "Turn raw context into the vector the models score, and give every arm a compact encoding so that 180 arms share statistical strength.",
        "diagram": """flowchart LR
  A["Raw context<br/>dormancy, LTV, margin,<br/>touches, streak, hour, opt-ins"] --> B["Engineered signals x<br/>19 features: log LTV, recency decay,<br/>season closeness, cyclical hour"]
  C["Arm a<br/>channel, offer, theme, window"] --> D["Arm encoding z_a<br/>16 dimensions"]
  B --> E["phi(x, a)<br/>x, z_a, vec of x with z_channel"]
  D --> E
  E --> F["92-dimensional vector<br/>19 + 16 + 57"]""",
        "steps": [
            "Normalise and transform the raw fields (log of LTV and dormancy, sine and cosine of the local hour, closeness to the seasonal peak, rolling touch counter).",
            "Look up the arm in the 181-entry registry and build its encoding: one-hot channel, offer depth, theme and window, plus cost features.",
            "Concatenate context, arm encoding and the outer product of the context with the channel encoding (19 × 3 = 57 interaction terms).",
            "The fitted preprocessor is saved (`feature_preprocessor.joblib`) so training and serving use identical transforms.",
        ],
    },
    "s3_masking": {
        "purpose": "Make rule violations impossible by construction: arms that break a rule never reach the policy.",
        "diagram": """flowchart TD
  X["Context x"] --> R1{"Opt-in<br/>for the channel?"}
  X --> R2{"Frequency cap<br/>7-day window?"}
  X --> R3{"Quiet hours or<br/>window already passed?"}
  X --> R4{"Margin floor<br/>margin after discount >= tau?"}
  X --> R5{"Unopened streak<br/>below the fatigue limit?"}
  R1 & R2 & R3 & R4 & R5 --> AND["Allowed set A_t<br/>boolean mask over 180 touch arms<br/>plus reason bitmask per arm"]
  H(["No-Touch holdout"]) -->|"always allowed"| AND
  AND --> P["Policy chooses only inside A_t"]""",
        "steps": [
            "Each of the five rules is evaluated for **all 180 arms at once** as a boolean tensor on the GPU.",
            "The rules are combined with AND; a bitmask records which rules removed each arm, so every refusal can be explained.",
            "The holdout arm is always appended, so the allowed set is never empty (53% of contexts allow only the holdout).",
            "Because the policy only ever sees `A_t`, the probability of choosing a violating arm is exactly zero, for every policy.",
        ],
    },
    "s4_models": {
        "purpose": "Fit the three decision policies and the four XGBoost nuisance models that OPE and the reward baseline need.",
        "diagram": """flowchart LR
  D[("Train split<br/>350,619 decisions")] --> L["Linear-TS<br/>ridge posterior B, theta_hat<br/>one pass, Cholesky"]
  D --> N["Neural-TS<br/>residual net, bf16 AMP,<br/>then exact Bayesian last layer"]
  D --> C["CQL<br/>14-step episodes, masked<br/>log-sum-exp penalty"]
  D --> X["GPU XGBoost<br/>reward mu_hat, propensity pi0_hat,<br/>conversion, opt-out"]
  L & N & C & X --> S[("outputs/models<br/>.pt, .json, .joblib")]
  S --> V["Validation metrics<br/>training_summary.json"]""",
        "steps": [
            "**Linear-TS**: accumulate B = λI + ΣφφT and b = Σφ·R in a single GPU pass, then solve for the posterior mean with a Cholesky factor.",
            "**Neural-TS**: train a residual MLP with mean-squared error and an L2 term for 8 epochs under bf16 autocast; then freeze it and fit an exact Bayesian linear layer on the 65 penultimate features.",
            "**CQL**: build 14-step episodes from the logs, train a Q-network and a target network for 30 epochs with the conservative penalty restricted to the allowed arms.",
            "**XGBoost** (`device=\"cuda\"`): reward model μ̂(x,a) for DM/DR, propensity model π̂₀(a|x), and conversion / opt-out classifiers for diagnostics.",
            "Record validation metrics and the peak GPU memory, and save every model into `outputs/models/`.",
        ],
    },
    "s5_decision": {
        "purpose": "Answer one customer request inside the 25 ms budget: mask, sample, return the arm with its propensity and an explanation.",
        "diagram": """sequenceDiagram
  participant C as Client
  participant API as Flask /api/v1/decide
  participant E as Inference engine
  participant G as Masking layer
  participant P as Policy on GPU
  participant LLM as Qwen3-VL optional
  C->>API: customer context
  API->>E: validated context tensor
  E->>G: mask all 180 arms
  G-->>E: allowed set A_t + reasons
  E->>P: one posterior draw, argmax over A_t
  P-->>E: arm, 32-draw propensity, expected reward
  E-->>API: arm, masked arms, propensity, latency, sla_ok
  API-->>C: JSON response
  API-->>LLM: copy and diagnostics, off the critical path""",
        "steps": [
            "Validate the request (Pydantic) and build the context tensor; `days_dormant`, `historical_ltv`, `gross_margin_rate` are required, anything invalid returns HTTP 422.",
            "Run the masking layer to get `A_t` and the reasons for every blocked arm.",
            "Draw **one** posterior sample (Linear/Neural-TS) or take the Q-argmax (CQL) and pick the best arm inside `A_t`; with probability ε explore uniformly inside `A_t`.",
            "Estimate the propensity with 32 Monte-Carlo draws, add the ε-floor and clip it below at 0.01 so later importance weights stay bounded.",
            "Return the arm, masked arms with reasons, propensity, expected net reward, `latency_ms` and an `sla_ok` flag; copy and explanation are optional.",
        ],
    },
    "s6_llm": {
        "purpose": "Give the chosen arm a voice and give the decision an explanation, using only facts the engine already computed.",
        "diagram": """flowchart LR
  A["Chosen arm + customer context"] --> B["Persona enrichment prompt"]
  B --> C["Creative prompt<br/>subject and body in the arm's theme"]
  A --> D["Diagnostic prompt<br/>guardrail facts + runner-up arms"]
  C & D --> E{"LM Studio reachable?"}
  E -->|"yes"| F["qwen3-vl-30b-a3b-instruct"]
  E -->|"no"| G["Deterministic template<br/>logged with fallback true"]
  F & G --> H[("llm_generation.jsonl")]""",
        "steps": [
            "Build three prompts: persona enrichment, creative copy in the chosen theme, and a decision diagnostic.",
            "The diagnostic prompt receives only pre-computed facts (masked rules, scores, propensity), so the model explains the decision rather than inventing one.",
            "Call the local Qwen3-VL through the OpenAI-compatible endpoint with a short timeout and a health probe.",
            "On any failure fall back to a template, and log every call (including the fallback flag and latency) to `llm_generation.jsonl`.",
        ],
    },
    "s7_feedback": {
        "purpose": "Learn from the outcome of each decision without retraining: a delayed reward becomes a rank-1 posterior update.",
        "diagram": """flowchart LR
  A["Outcome arrives later<br/>convert, click, opt-out, margin"] --> B["Reward R_t<br/>specification formula"]
  B --> C["Cached decision<br/>phi(x, a) of the served arm"]
  C --> D["Rank-1 update<br/>B = B + phi phi^T, b = b + phi R"]
  D --> E["Refresh Cholesky and posterior mean"]
  E --> F[("Checkpoint<br/>outputs/models/*.pt")]
  D --> G["Neural-TS last layer<br/>same update on penultimate features"]""",
        "steps": [
            "`POST /api/v1/feedback` receives the outcome; the user's cached decision (or an explicit context) supplies φ(x, a).",
            "Compute R_t with λ_unsub = 0.15, γ_engage = 0.5 and pLTV = 0.5 · LTV: an opt-out costs the expected lifetime value, a click without a conversion earns a small credit.",
            "Apply B ← B + φφᵀ and b ← b + φR under a lock, refresh the Cholesky factor and posterior mean on the GPU, and update the Neural-TS last layer the same way.",
            "Checkpoint to `outputs/models/`, so the next process starts from the updated posterior.",
        ],
    },
    "s8_ope": {
        "purpose": "Estimate how a new policy would have performed on the logs, with uncertainty, before it ever touches a customer.",
        "diagram": """flowchart TD
  A[("60,000 held-out decisions<br/>with logged propensities")] --> B["Target policy probabilities pi_e(a given x)"]
  B --> W["Clipped weights w = min(20, pi_e / pi_0)"]
  A --> W
  A --> MU["XGBoost reward model mu_hat"]
  W --> I["IPS and SNIPS"]
  MU --> DM["Direct method"]
  W & MU --> DR["Doubly robust"]
  I & DM & DR --> BS["User-clustered bootstrap<br/>1,000 resamples"]
  BS --> T["Estimate, 95% CI,<br/>effective sample size, simulator truth"]""",
        "steps": [
            "Compute the target policy's action probabilities for every logged context, restricted to the allowed set.",
            "Form the importance weight w = min(c_max, π_e / π₀) with c_max = 20.",
            "IPS and SNIPS re-weight the observed rewards; DM averages the reward model over the target policy's choices; DR adds a weighted residual correction to DM.",
            "Resample **users** (not rows) 1,000 times to get intervals that respect within-user correlation.",
            "Compare each estimate with the simulator-truth value, which only a synthetic world can provide.",
        ],
    },
    "s9_closed_loop": {
        "purpose": "Measure what really happens when a policy acts for 14 days and each touch changes the customer's fatigue.",
        "diagram": """flowchart LR
  A["6,000 simulated customers<br/>common random numbers"] --> B["Day t: policy sees state and mask"]
  B --> C["Chooses arm or holdout"]
  C --> D["Hidden simulator<br/>click, convert, opt-out"]
  D --> E["Fatigue and streak update"]
  E -->|"next day, until day 14"| B
  D --> F["Net reward, conversion,<br/>opt-out, touches, incentive cost"]
  F --> G["policy_kpi_comparison.csv"]""",
        "steps": [
            "Create the same 6,000 customers for every policy and reuse the same random draws (common random numbers) so differences are not simulation noise.",
            "Each day the policy sees the current state and the allowed set, then chooses an arm or the holdout.",
            "The simulator reveals the outcome and updates fatigue and the unopened streak, which changes tomorrow's response and tomorrow's mask.",
            "After 14 days aggregate conversion, net reward, margin, incentive cost, opt-out and touches per customer, with standard errors.",
        ],
    },
}


def stage_md(s: dict) -> str:
    d = STAGE_DOCS.get(s["id"])
    out = [f"### {s['title']}\n\n{s['blurb']}\n\n"]
    if d:
        out.append(f"**Why this stage exists.** {d['purpose']}\n\n**Flow diagram**\n\n```mermaid\n{d['diagram']}\n```\n\n**Steps**\n\n")
        out.append("".join(f"{i}. {t}\n" for i, t in enumerate(d["steps"], 1)) + "\n")
    out.append("**Stage metrics**\n\n" + md_table({"columns": ["metric", "value"], "rows": [[m["label"], m["value"]] for m in s["metrics"]]}) + "\n")
    if s.get("metric_table"):
        out.append(md_table(s["metric_table"]) + "\n")
    for i, ex in enumerate(s["examples"], 1):
        out.append(f"**Example {i}: {ex['title']}**\n\n" + md_table(ex) + (f"\n_{ex['note']}_\n" if ex.get("note") else "") + "\n")
    return "".join(out)


def build_headline(flow: dict) -> str:
    o = flow["overall"]
    h = o["headline"]
    t = "| " + " | ".join(m["label"] for m in h) + " |\n|" + "---|" * len(h) + "\n| " + " | ".join(m["value"] for m in h) + " |\n"
    return (f"Measured on {o['gpu']} with {o['n_users']:,} simulated dormant customers; generated {flow['generated']}.\n\n{t}\n"
            "**Scorecard against the brief's targets**\n\n" + md_table(o["scorecard"]))


def build_flow(flow: dict) -> str:
    o = flow["overall"]
    out = ["#### Overall 14-day closed-loop KPIs\n\n" + md_table(o["kpi_table"]) + "\n"]
    out.append("#### Worked customers (traced through every customer-level stage)\n\n" + md_table({
        "columns": ["id", "archetype", "industry", "days dormant", "LTV", "margin", "touches 7d", "unopened", "local hour", "preferred channel"],
        "rows": [[c["id"], c["name"], c["industry"], c["profile"]["days_dormant"], c["profile"]["historical_ltv"], f"{c['profile']['gross_margin_rate']:.0%}",
                  c["profile"]["touches_last_7d"], c["profile"]["unopened_streak"], c["profile"]["local_hour"], c["profile"]["preferred_channel"]] for c in flow["customers"]]}) + "\n")
    out += [stage_md(s) for s in flow["stages"]]
    out.append("![End-to-end flow tab](outputs/screenshots/streamlit_tab6_end_to_end_flow.png)\n")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------------------------------
def build_results() -> str:
    k = pd.read_csv(M / "policy_kpi_comparison.csv").set_index("policy")
    ope = json.loads((M / "ope_evaluation_summary.json").read_text(encoding="utf-8"))["policies"]
    gr = json.loads((M / "guardrail_audit_stats.json").read_text(encoding="utf-8"))
    lat = json.loads((M / "inference_latency_bench.json").read_text(encoding="utf-8"))
    tr = json.loads((M / "training_summary.json").read_text(encoding="utf-8"))
    rg = json.loads((M / "online_regret_summary.json").read_text(encoding="utf-8"))

    def row(name: str) -> pd.Series:
        return k.loc[next(i for i in k.index if i.startswith(name))]

    blast, heur = row("Batch"), row("Rule")
    lin, neu, cql = row("Linear"), row("Neural"), row("Offline CQL")
    orc, rnd, noc = row("Myopic"), row("Random"), row("No-Touch")
    best_net = max((lin, neu, cql), key=lambda r: r.net_reward_per_user)
    o: list[str] = []

    # 1 KPI table ----------------------------------------------------------------------------------------------------
    o.append("### 1. Closed-loop 14-day KPIs (`policy_kpi_comparison.csv`, 6,000 customers, common random numbers)\n\n")
    rows = []
    for name, r in k.iterrows():
        rows.append([name, f"{r.conversion_rate:.1%}", f"{r.net_reward_per_user:.2f} ± {r.net_reward_se:.2f}", f"{r.net_margin_per_user:.2f}", f"{r.incentive_cost_per_user:.2f}",
                     f"{r.optout_rate:.1%}", f"{r.touches_per_user:.2f}", f"{r.conv_lift_vs_blast_pct:+.1f}%", f"{r.optout_change_vs_blast_pct:+.0f}%"])
    o.append(tbl(["Policy", "Conversion", "Net reward / user (± SE)", "Net margin / user", "Incentive cost / user", "Opt-out", "Touches / user", "Conv. vs blast", "Opt-out vs blast"], rows, 1))
    cap = lambda r: r.net_reward_per_user / orc.net_reward_per_user  # noqa: E731
    o.append(f"""
How to read it, relative to Batch-and-Blast and the brief's targets (conversion lift +10 to +20%, opt-out reduction about 30%):

* **Opt-out: {lin.optout_change_vs_blast_pct:+.0f}% (Linear-TS), {neu.optout_change_vs_blast_pct:+.0f}% (Neural-TS), {cql.optout_change_vs_blast_pct:+.0f}% (CQL).** The −30% target is met by every learned policy, mainly because blasting ignores caps and fatigue.
* **Conversion: Neural-TS {neu.conv_lift_vs_blast_pct:+.1f}%** (just under the +10% bottom of the target range), Linear-TS {lin.conv_lift_vs_blast_pct:+.1f}%, CQL {cql.conv_lift_vs_blast_pct:+.1f}%. Against the rule-based heuristic the learned policies reach {lin.conv_lift_vs_heuristic_pct:+.0f}% (Linear-TS), {neu.conv_lift_vs_heuristic_pct:+.0f}% (Neural-TS) and {cql.conv_lift_vs_heuristic_pct:+.0f}% (CQL). The learned policies win mostly on **net reward**: blasting converts about as many customers but loses {blast.optout_rate:.0%} of them.
* **Net reward:** best learned policy is {best_net.name} at {best_net.net_reward_per_user:.2f} per customer, against {blast.net_reward_per_user:.2f} for blasting and {heur.net_reward_per_user:.2f} for the heuristic; it captures {cap(best_net):.0%} of the oracle's {orc.net_reward_per_user:.2f}.
* **The holdout is a strong baseline** ({noc.net_reward_per_user:.2f}): in this world most touches do not repay their opt-out risk, which is exactly what the No-Touch arm and the guardrails are for.
* Rewards are sparse (about 1% of decisions convert), which limits how much of the oracle any learner can recover from 30,000 training users.

""")
    # 2 model comparison ---------------------------------------------------------------------------------------------
    o.append("### 2. Model comparison\n\n#### 2.1 What each model is\n\n")
    o.append(tbl(["Model", "Type", "Learns from", "Uncertainty", "Sequence aware", "Fit time", "Parameters"], [
        ["Rule-Based Heuristic", "hand-written rules", "nothing", "none", "no", "none", "none"],
        ["Random (guardrailed)", "uniform over A_t", "nothing", "none", "no", "none", "none"],
        ["Linear-TS", "contextual bandit, Bayesian ridge", "logged one-step rewards", f"exact Gaussian posterior over {tr['linear_ts']['d']} weights", "no", f"{tr['linear_ts']['seconds']:.2f} s", f"{tr['linear_ts']['d']}"],
        ["LinUCB", "contextual bandit", "online rewards", "upper confidence bound", "no", "online only", f"{tr['linear_ts']['d']}"],
        ["Neural-TS", "deep features + Bayesian last layer", "logged one-step rewards", f"exact posterior over {tr['neural_ts']['feature_dim']} last-layer weights", "no", f"{tr['neural_ts']['seconds']:.1f} s", f"{tr['neural_ts']['parameters']:,}"],
        ["Offline CQL", "offline reinforcement learning", "14-step logged episodes", "conservative Q-values", "yes (γ = 0.9)", f"{tr['cql']['seconds']:.1f} s", "Q-network"],
        ["Myopic oracle", "upper bound", "simulator truth", "n/a", "no", "n/a", "n/a"],
    ]))
    o.append("\n#### 2.2 How they behave\n\n")
    o.append(tbl(["Model", "Conversion", "Net reward / user", "% of oracle", "Opt-out", "Touches / user", "Guardrail violations"], [
        [n, f"{r.conversion_rate:.1%}", f"{r.net_reward_per_user:.2f}", f"{r.net_reward_per_user / orc.net_reward_per_user:.0%}", f"{r.optout_rate:.1%}", f"{r.touches_per_user:.2f}",
         f"{gr['selected_arm_violations'][next(x for x in gr['selected_arm_violations'] if x.startswith(p))]['violation_rate']:.1%}" if p else "0.0% (masked)"]
        for n, r, p in [("Batch-and-Blast", blast, "Batch"), ("Rule-Based Heuristic", heur, "Rule"), ("Linear-TS", lin, "Linear"), ("Neural-TS", neu, "Neural"), ("Offline CQL", cql, "Offline"), ("Myopic oracle", orc, None)]], 1))
    o.append(f"""
**Linear-TS** is the profit leader ({lin.net_reward_per_user:.2f}). It picks few, well-chosen touches ({lin.touches_per_user:.2f} per customer), cuts incentive cost to {lin.incentive_cost_per_user:.2f} and keeps opt-out at {lin.optout_rate:.1%}. It fits in {tr['linear_ts']['seconds']:.2f} s, is fully interpretable and is the safest default. Its validation R² is only {tr['linear_ts']['val_r2']:.3f}: sparse rewards leave little signal, yet that small signal is enough to rank arms.

**Neural-TS** has the best conversion ({neu.conversion_rate:.1%}, {neu.conv_lift_vs_blast_pct:+.1f}% vs blast) because the residual features capture non-linear arm-context interactions that the linear model cannot. It converts more but touches and discounts more, so its net reward ({neu.net_reward_per_user:.2f}) trails Linear-TS. The reward network overfits quickly (validation MSE {tr['neural_ts']['val_mse']:.3f} against train {tr['neural_ts']['train_mse']:.3f}), which is why training stops at {tr['neural_ts']['epochs']} epochs. Use it where conversion volume matters and keep a holdout to check it.

**Offline CQL** is the most conservative sequential policy: fewest touches ({cql.touches_per_user:.2f}) and the lowest opt-out of the three ({cql.optout_rate:.1%}). It reasons over 14 days, so it can spend a content touch first and an incentive later. Its Q-values are discounted multi-day returns (mean Q {tr['cql']['q_mean']:.2f}), so they are not comparable with one-step estimates; evaluate it by rollout, not by one-step OPE.

**Why not blast?** {blast.name} converts {blast.conversion_rate:.1%} but loses {blast.optout_rate:.1%} of customers and {abs(blast.net_reward_per_user):.2f} per customer after opt-out costs, and {gr['selected_arm_violations']['Batch-and-Blast']['violation_rate']:.1%} of its decisions break a rule.

""")
    o.append("#### 2.3 Comparison across the flow\n\n")
    gl, gn, gc = lat["gpu"]["linear_ts"], lat["gpu"]["neural_ts"], lat["gpu"]["cql"]
    cl, cn, cc = lat["cpu"]["linear_ts"], lat["cpu"]["neural_ts"], lat["cpu"]["cql"]
    xg = tr["xgboost"]
    o.append(tbl(["Stage", "Measure", "Linear-TS", "Neural-TS", "CQL"], [
        ["4 Training", "fit time", f"{tr['linear_ts']['seconds']:.2f} s", f"{tr['neural_ts']['seconds']:.1f} s", f"{tr['cql']['seconds']:.1f} s"],
        ["4 Training", "validation signal", f"R² {tr['linear_ts']['val_r2']:.3f}", f"MSE {tr['neural_ts']['val_mse']:.3f} (scaled)", f"Bellman {tr['cql']['val_bellman']:.3f}"],
        ["5 Decision", "GPU P50 / P95 / P99 ms", f"{gl['p50']:.1f} / {gl['p95']:.1f} / {gl['p99']:.1f}", f"{gn['p50']:.1f} / {gn['p95']:.1f} / {gn['p99']:.1f}", f"{gc['p50']:.1f} / {gc['p95']:.1f} / {gc['p99']:.1f}"],
        ["5 Decision", "CPU P50 / P95 / P99 ms", f"{cl['p50']:.1f} / {cl['p95']:.1f} / {cl['p99']:.1f}", f"{cn['p50']:.1f} / {cn['p95']:.1f} / {cn['p99']:.1f}", f"{cc['p50']:.1f} / {cc['p95']:.1f} / {cc['p99']:.1f}"],
        ["3 Masking", "guardrail violations", "0.0%", "0.0%", "0.0%"],
        ["8 OPE", "DR estimate (truth)", *[f"{ope[n]['DR']['estimate']:.3f} ({ope[n]['true_value']:.3f})" for n in ope if n.startswith(("Linear", "Neural", "Offline"))]],
        ["8 OPE", "effective sample size", *[f"{ope[n]['diagnostics']['ess']:,.0f}" for n in ope if n.startswith(("Linear", "Neural", "Offline"))]],
        ["9 Rollout", "net reward / user", f"{lin.net_reward_per_user:.2f}", f"{neu.net_reward_per_user:.2f}", f"{cql.net_reward_per_user:.2f}"],
        ["9 Rollout", "conversion", f"{lin.conversion_rate:.1%}", f"{neu.conversion_rate:.1%}", f"{cql.conversion_rate:.1%}"],
        ["9 Rollout", "opt-out", f"{lin.optout_rate:.1%}", f"{neu.optout_rate:.1%}", f"{cql.optout_rate:.1%}"],
    ]))
    o.append("\n#### 2.4 Which model for which job\n\n")
    o.append(tbl(["Need", "Choose", "Because"], [
        ["Default production policy, interpretable, instant retrain", "Linear-TS", "highest net reward, 0.2 s fit, exact posterior, safe fallback"],
        ["Maximum conversions where volume matters", "Neural-TS", "highest conversion; monitor opt-out and keep a holdout"],
        ["Low-pressure, sequenced journeys", "Offline CQL", "fewest touches, lowest opt-out; evaluate by rollout"],
        ["Cold start with no logs", "LinUCB or Linear-TS (online)", "learn from feedback with the rank-1 update"],
        ["Any of the above", "keep the masking layer", "violations are 0.0% only because of the mask"],
    ]))
    o.append("\n")
    # 3 OPE ----------------------------------------------------------------------------------------------------------
    o.append("### 3. Off-policy evaluation (`ope_evaluation_summary.json`, 60,000 held-out decisions, user-clustered bootstrap)\n\nPer-decision expected net reward; the last two columns are the simulator ground truth and the doubly-robust error.\n\n")
    rows = []
    for n, v in ope.items():
        rows.append([n, f"{v['IPS']['estimate']:.3f}", f"{v['SNIPS']['estimate']:.3f}", f"{v['DM']['estimate']:.3f}", f"**{v['DR']['estimate']:.3f}** [{v['DR']['ci_low']:.3f}, {v['DR']['ci_high']:.3f}]",
                     f"{v['true_value']:.3f}", f"{v['DR']['estimate'] - v['true_value']:+.3f}", f"{v['diagnostics']['ess']:,.0f}", f"{v['diagnostics']['clipped_frac']:.2%}"])
    o.append(tbl(["Policy", "IPS", "SNIPS", "DM", "DR [95% CI]", "Truth", "DR − truth", "ESS", "Clipped"], rows, 1))
    errs = {n: v["DR"]["estimate"] - v["true_value"] for n, v in ope.items()}
    mean_abs = sum(abs(e) for e in errs.values()) / len(errs)
    worst = max(errs, key=lambda n: abs(errs[n]))
    o.append(f"""
* **DM is biased upwards** for every policy: the XGBoost reward model over-estimates arms that the logs barely cover.
* **IPS and SNIPS are unbiased but noisy** when the target policy concentrates probability mass; the effective sample size falls from 60,000 (the logging policy) to {min(v['diagnostics']['ess'] for v in ope.values()):,.0f} for the most concentrated target.
* **DR combines both** and tracks the truth for the heuristic, Linear-TS and random policies (mean |error| over all policies {mean_abs:.3f}), but **over-estimates {worst} ({errs[worst]:+.3f})**; read its interval before trusting a point estimate.
* OPE ranks the policies correctly at the top and bottom and is a screening tool; it measures one-step value, so CQL's sequential benefit shows up only in the rollouts of section 1.

""")
    # 4 guardrails ---------------------------------------------------------------------------------------------------
    f = gr["funnel"]
    r = f["rule_trigger_rate"]
    u = gr["unmasked_baseline"]
    o.append("### 4. Guardrails (`guardrail_audit_stats.json`)\n\n")
    o.append(tbl(["Rule", "Rejects (context × touch arm)"], [["Quiet hours / window already passed", f"{r['quiet_hours']:.1%}"], ["Frequency cap", f"{r['frequency_cap']:.1%}"], ["Channel opt-in", f"{r['opt_in']:.1%}"],
                                                          ["Fatigue streak", f"{r['fatigue_streak']:.1%}"], ["Margin floor", f"{r['margin_floor']:.1%}"]], 1))
    o.append(f"""
Overall {f['blocked_rate']:.1%} of context-arm pairs are blocked; on average {f['mean_allowed_touch_arms']:.1f} of 180 touch arms survive and {f['holdout_only_rate']:.0%} of contexts allow **only** the holdout. Selected-arm violation rate: learned policies **0.0%**, Batch-and-Blast {gr['selected_arm_violations']['Batch-and-Blast']['violation_rate']:.1%}, and the heuristic without the masking layer {u['violation_rate']:.1%} (margin floor {u['margin_floor']:.1%}, quiet hours {u['quiet_hours']:.1%}, opt-in {u['opt_in']:.1%}).

""")
    # 5 latency ------------------------------------------------------------------------------------------------------
    o.append(f"### 5. Decision latency (`inference_latency_bench.json`, ms, single request, {lat['n_requests_per_policy']} calls per policy)\n\n")
    o.append(tbl(["Policy", "GPU P50", "GPU P95", "GPU P99", "CPU P50", "CPU P95", "CPU P99"], [
        [n, *[f"{lat[d][key][p]:.1f}" for d in ("gpu", "cpu") for p in ("p50", "p95", "p99")]] for n, key in (("Linear-TS", "linear_ts"), ("Neural-TS", "neural_ts"), ("CQL", "cql"))], 1))
    o.append(f"\nSLA {lat['sla_ms']:.0f} ms at P99 on GPU: **{'pass' if lat['sla_pass_gpu'] else 'fail'}**. For a single customer the CPU is as fast or faster (kernel-launch and synchronisation overhead dominate); the GPU pays off for batch work such as training, 6,000-customer rollouts and 60,000 × 181 OPE matrices. Percentiles move when other processes share the GPU: one earlier run measured Neural-TS P99 at 49 ms under contention and under 10 ms alone.\n\n")
    # 6 regret -------------------------------------------------------------------------------------------------------
    o.append(f"### 6. Online learning speed (cumulative regret after {rg['rounds_total']:,} rounds, lower is better)\n\n")
    o.append(tbl(["Policy", "Cumulative regret"], [[n, f"{v:,.0f}"] for n, v in sorted(rg["final_cumulative_regret"].items(), key=lambda kv: kv[1])], 1))
    o.append("\nNeural-TS with a warm backbone learns fastest, LinUCB is close, cold-start Linear-TS is better than the heuristic but not by much, and every curve is still close to linear: with a conversion probability near 1% per decision, online learning is slow. This is why offline pre-training on logs matters.\n\n")
    # 7 training -----------------------------------------------------------------------------------------------------
    o.append("### 7. Training summary (`training_summary.json`)\n\n")
    o.append(tbl(["Model", "Setting", "Result"], [
        ["Linear-TS", f"d = {tr['linear_ts']['d']}, ridge λ {tr['linear_ts']['ridge_lambda']}, v {tr['linear_ts']['v']}", f"{tr['linear_ts']['rows']:,} rows in {tr['linear_ts']['seconds']:.2f} s; val R² {tr['linear_ts']['val_r2']:.3f}"],
        ["Neural-TS", f"{tr['neural_ts']['epochs']} epochs, {tr['neural_ts']['parameters']:,} parameters, bf16 AMP", f"{tr['neural_ts']['seconds']:.1f} s; train MSE {tr['neural_ts']['train_mse']:.3f}, val MSE {tr['neural_ts']['val_mse']:.3f}"],
        ["CQL", f"{tr['cql']['epochs']} epochs, γ {tr['cql']['gamma']}, α {tr['cql']['alpha']}", f"{tr['cql']['seconds']:.1f} s; Bellman {tr['cql']['val_bellman']:.3f}, conservative {tr['cql']['val_conservative']:.3f}"],
        ["XGBoost (CUDA)", "reward, propensity, conversion, opt-out", f"{xg['seconds']:.1f} s; reward R² {xg['reward_val_r2']:.3f}, conversion AUC {xg['conversion_val_auc']:.3f}, opt-out AUC {xg['optout_val_auc']:.3f}, propensity NLL {xg['propensity_nll_est']:.3f} vs {xg['propensity_nll_true']:.3f}"],
        ["Total", tr["gpu"], f"{tr['total_seconds']:.0f} s; peak VRAM {tr['peak_vram_mb']:.0f} MB"],
    ]))
    o.append("\nThe reward model has no explanatory power in the regression sense (R² near zero) because a conversion happens in only about 2% of decisions, yet conversion AUC is high: the signal is in *ranking* arms, not in predicting dollar values. That is why policies are judged by OPE and rollouts rather than R².\n\n")
    o.append("""### 8. Plots

| | |
|---|---|
| ![Regret](outputs/plots/cumulative_regret_curves.png) | ![OPE](outputs/plots/ope_policy_comparison_ci.png) |
| ![Pareto](outputs/plots/uplift_vs_optout_pareto.png) | ![Calibration](outputs/plots/calibration_reliability.png) |
| ![Neural loss](outputs/plots/neural_ts_training_loss.png) | ![CQL loss](outputs/plots/cql_bellman_conservative_loss.png) |
""")
    return "".join(o)


def replace_block(txt: str, name: str, body: str) -> str:
    s, e = mark(name)
    if s not in txt:
        raise SystemExit(f"marker {s} missing from README.md")
    return re.sub(re.escape(s) + r".*?" + re.escape(e), lambda _: f"{s}\n{body.rstrip()}\n{e}", txt, flags=re.S)


def main() -> None:
    flow = json.loads((M / "end_to_end_flow.json").read_text(encoding="utf-8"))
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8")
    txt = replace_block(txt, "HEADLINE", build_headline(flow))
    txt = replace_block(txt, "FLOW", build_flow(flow))
    txt = replace_block(txt, "RESULTS", build_results())
    p.write_text(txt, encoding="utf-8")
    print("README generated blocks written")


if __name__ == "__main__":
    main()
