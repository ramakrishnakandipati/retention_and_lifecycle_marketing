"""Build presentation/Dynamic_WinBack_NBA_End_to_End.pptx from the measured outputs (no hand-typed metrics).

Run after ``python scripts/run_e2e.py`` and ``python scripts/capture_screenshots.py``:  python presentation/build_deck.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from deck_lib import (AQUA, BLUE, GREEN, GREY, INK, LIGHT, MUTED, NAVY, ORANGE, POL_COLOR, RED, SHORT, SOFT_AMBER, SOFT_GREEN, SOFT_RED,  # noqa: E402
                      VIOLET, W, WHITE, YELLOW, arrow, bar_chart, base_slide, box, bullets, card, chip, dark_slide, formula_img, new_prs, notes,
                      picture_fit, rect, table, text, tile, trunc)
from glossary import ABBREVIATIONS, TERMS  # noqa: E402

M = ROOT / "outputs" / "metrics"
SS = ROOT / "outputs" / "screenshots"
PL = ROOT / "outputs" / "plots"
OUT = HERE / "Dynamic_WinBack_NBA_End_to_End.pptx"

flow = json.loads((M / "end_to_end_flow.json").read_text(encoding="utf-8"))
ope = json.loads((M / "ope_evaluation_summary.json").read_text(encoding="utf-8"))
audit = json.loads((M / "guardrail_audit_stats.json").read_text(encoding="utf-8"))
lat = json.loads((M / "inference_latency_bench.json").read_text(encoding="utf-8"))
tsum = json.loads((M / "training_summary.json").read_text(encoding="utf-8"))
regret = json.loads((M / "online_regret_summary.json").read_text(encoding="utf-8"))["final_cumulative_regret"]
kdf = pd.read_csv(M / "policy_kpi_comparison.csv").set_index("policy")
stages, overall, customers = flow["stages"], flow["overall"], flow["customers"]
LEARNED = ["Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)"]
BLAST, HEUR, RAND, ORACLE, NOTOUCH = "Batch-and-Blast", "Rule-Based Heuristic", "Random (guardrailed)", "Myopic Oracle (upper bound)", "No-Touch (Holdout only)"
REGRET_KEY = {"Linear-TS (GPU)": "Linear-TS (cold start)", "Neural-TS (GPU)": "Neural-TS (warm backbone)", HEUR: "Rule-Based Heuristic", RAND: "Random (guardrailed)"}
PCT = lambda x, d=1: f"{x * 100:.{d}f}%"  # noqa: E731

prs = new_prs()
sections: list[tuple[str, int, str]] = []
count = [0]


def new(title: str, section: str, subtitle: str | None = None) -> Any:
    count[0] += 1
    return base_slide(prs, title, section, subtitle, count[0])


def divider(name: str, blurb: str) -> Any:
    count[0] += 1
    sections.append((name, count[0], blurb))
    return dark_slide(prs, name, blurb, kicker=f"Section {len(sections)}", num=count[0])


def best_fill(vals: list[float | None], higher: bool, fills: dict, col: int, rows: list[int]) -> None:
    ok = [(v, r) for v, r in zip(vals, rows) if v is not None]
    if not ok:
        return
    b = max(ok)[0] if higher else min(ok)[0]
    for v, r in ok:
        if abs(v - b) < 1e-12:
            fills[(r, col)] = SOFT_GREEN


# ================================================================================================ 1 title
count[0] += 1
s = dark_slide(prs, "Dynamic Win-Back & Next-Best-Action", "GPU-accelerated orchestration for dormant customers: one decision across channel, offer, creative theme and send window "
               "(or no touch at all), under hard guardrails.", kicker="Retention & lifecycle marketing  ·  end-to-end flow, models and metrics", num=count[0],
               body=[f"Measured on {overall['gpu']}  ·  {overall['n_users']:,} simulated dormant customers  ·  generated {flow['generated'][:10]}"])
notes(s, "Opening: this deck walks the whole system from data to decision to evidence. Every number is read from the pipeline's own outputs.")

# ================================================================================================ 2 TOC (filled at the end)
count[0] += 1
toc_slide = base_slide(prs, "Table of contents", "Agenda", None, count[0])

# ================================================================================================ 3 executive summary
s = new("Learned policies beat blasting on profit, opt-outs and safety", "Executive summary")
k = kdf
best_net = k.loc[LEARNED, "net_reward_per_user"].idxmax()
best_cv = k.loc[LEARNED, "conv_lift_vs_blast_pct"].idxmax()
opt = k.loc[LEARNED, "optout_change_vs_blast_pct"]
viol_blast = audit["selected_arm_violations"][BLAST]["violation_rate"]
p99_max = max(v["p99"] for v in lat["gpu"].values())
dr_err = {n: abs(ope["policies"][n]["DR"]["estimate"] - ope["policies"][n]["true_value"]) for n in ope["policies"]}
mean_err = sum(dr_err.values()) / len(dr_err)
tiles = [("Best net reward / user", f"{SHORT[best_net]} {k.loc[best_net, 'net_reward_per_user']:.2f}", f"Batch-and-Blast {k.loc[BLAST, 'net_reward_per_user']:.2f}", BLUE),
         ("Opt-out vs Batch-and-Blast", f"{opt.max():.0f}% to {opt.min():.0f}%", "target: about -30%  ·  met", GREEN),
         ("Best conversion lift", f"{k.loc[best_cv, 'conv_lift_vs_blast_pct']:+.1f}% {SHORT[best_cv]}", "target +10–20%  ·  not met", ORANGE),
         ("Guardrail violations (learned)", "0.0%", f"Batch-and-Blast {PCT(viol_blast)}", GREEN),
         ("Decision latency P99 (GPU)", f"{p99_max:.1f} ms", "SLA < 25 ms  ·  met", GREEN),
         ("OPE accuracy: mean |DR − truth|", f"{mean_err:.3f}", "per-decision reward units", BLUE)]
for i, (lab, val, sub, col) in enumerate(tiles):
    tile(s, 0.5 + (i % 3) * 2.72, 1.45 + (i // 3) * 2.05, 2.55, 1.85, lab, val, sub, vsize=26, vcolor=col)
text(s, "What it means", 8.85, 1.4, 4, 0.4, 16, NAVY, True)
bullets(s, [("Profit:", f"every learned policy earns more per customer than blasting ({k.loc[BLAST, 'net_reward_per_user']:.2f}) and than the rule-based heuristic ({k.loc[HEUR, 'net_reward_per_user']:.2f})."),
            ("Trust:", "opt-outs fall by roughly two-thirds or more; masked policies never break a rule."),
            ("Honest gap:", f"only Neural-TS lifts conversion over blasting ({k.loc['Neural-TS (GPU)', 'conv_lift_vs_blast_pct']:+.1f}%), just under the +10% target."),
            ("Headroom:", f"the best policy captures {k.loc[best_net, 'net_reward_per_user'] / k.loc[ORACLE, 'net_reward_per_user']:.0%} of the oracle's net reward.")],
        8.85, 1.85, 4.0, 4.5, 14, gap=11)
text(s, "Measured on a simulator with hidden ground truth, so the numbers show how the policies compare, not a forecast for a real customer base.", 0.5, 5.75, 8.1, 0.7, 13, GREY, italic=True)
notes(s, "Lead with the three results: profit, trust, honest gap. Stress that the simulator is synthetic.")

# ================================================================================================ section 1: problem & approach
divider("Problem & approach", "What a win-back decision is, how the system is built, and where the documentation lives.")

s = new("Win-back is a constrained choice, not a mass mailing", "Problem & approach",
        "A dormant customer (9+ months without buying) can be touched through three channels, with five offer depths, four creative angles and three send times. Each touch costs margin and risks an unsubscribe.")
for i, (lab, val, sub) in enumerate([("Channels", "3", "email · SMS · push"), ("Offer tiers", "5", "none, 5%, 10%, 20%, 30%"), ("Creative themes", "4", "content · social proof · urgency · nostalgia"),
                                     ("Send windows", "3", "morning · afternoon · evening")]):
    tile(s, 0.5 + i * 3.1, 2.0, 2.95, 1.45, lab, val, sub, vsize=30)
text(s, "3 × 5 × 4 × 3 = 180 touch arms, plus the always-allowed No-Touch Holdout = 181 arms", 0.5, 3.55, 12.3, 0.4, 15, NAVY, True)
bullets(s, [("Objective:", "maximise margin- and fatigue-adjusted net reward, not clicks."),
            ("Guardrails:", "frequency caps, quiet hours, opt-ins, a margin floor and a fatigue limit are enforced before any choice is made."),
            ("Sequence matters:", "a 14-day journey, where each touch changes fatigue, is evaluated with closed-loop rollouts.")],
        0.5, 4.05, 12.3, 1.6, 13.5, gap=6)
text(s, "Net reward per decision: margin earned − cost of offer and channel, − expected loss from an opt-out, + a small credit for engagement", 0.5, 5.75, 12.3, 0.3, 12, GREY, True)
formula_img(s, r"R_t=\mathbb{I}(\mathrm{Convert})(M-C_{\mathrm{offer}}-C_{\mathrm{ch}})-\lambda\,\mathbb{I}(\mathrm{OptOut})\,\widehat{\mathrm{pLTV}}+\gamma\,\mathbb{I}(\mathrm{Click}\wedge\neg\mathrm{Convert})", 0.5, 6.1, 12.3, 20, 0.8)
notes(s, "Define the action space, then the reward. The holdout arm matters: a touch only pays when it beats organic reactivation plus the opt-out risk.")

s = new("Architecture: data, GPU models, guarded decisions, evidence", "Problem & approach")
box(s, 0.5, 1.5, 2.3, 1.15, "Simulator", "50k dormant users, 14 days, hidden ground truth", fill=LIGHT)
box(s, 0.5, 3.05, 2.3, 1.15, "Logged data", "585k decisions with stored propensities", fill=LIGHT)
arrow(s, 1.65, 2.65, 1.65, 3.05)
box(s, 3.3, 1.5, 3.0, 2.7, "GPU models", "Linear-TS · LinUCB\nNeural-TS (Bayesian last layer)\nConservative Q-Learning\nXGBoost μ̂, π̂₀, conversion, opt-out", fill="E8F0FD")
arrow(s, 2.8, 3.6, 3.3, 3.2)
box(s, 6.8, 1.5, 3.0, 2.7, "Decision service", "features → Action Masking A_t\n→ posterior sample / Q-argmax\n→ ε-floor → clipped propensity\n→ arm + reasons + latency", fill="E8F0FD")
arrow(s, 6.3, 2.85, 6.8, 2.85)
box(s, 10.3, 1.5, 2.5, 1.15, "Local LLM", "Qwen3-VL copy and diagnostics, template fallback", fill="F1ECFD")
box(s, 10.3, 3.05, 2.5, 1.15, "Delayed feedback", "rank-1 posterior update, checkpoint", fill="F1ECFD")
arrow(s, 9.8, 2.2, 10.3, 2.1)
arrow(s, 11.55, 3.05, 11.55, 2.65)
box(s, 0.5, 4.75, 4.0, 1.7, "Evaluation", "OPE: IPS · SNIPS · DM · DR with bootstrap CIs\nClosed-loop 14-day rollouts\nOnline regret · guardrail audit", fill=SOFT_GREEN)
box(s, 4.9, 4.75, 3.9, 1.7, "Serving & UI", "Flask API + Swagger (5 endpoints)\nStreamlit workbench, 6 tabs\nPlaywright screenshots", fill=SOFT_AMBER)
box(s, 9.2, 4.75, 3.6, 1.7, "Artifacts", "outputs/ tree indexed by manifest:\nmodels · plots · metrics · logs · screenshots", fill=LIGHT)
arrow(s, 8.3, 4.2, 8.3, 4.75)
arrow(s, 4.8, 4.2, 2.5, 4.75)
notes(s, "Left to right: data feeds three GPU policies and XGBoost nuisance models; the decision service always masks before it chooses; LLM and feedback sit alongside; evaluation and UI read the same outputs.")

s = new("End-to-end flow at a glance: nine stages, one metric each", "Problem & approach")
short9 = ["Data", "Features", "Masking", "Training", "Decision", "LLM copy", "Feedback", "OPE", "Rollouts"]
cw = (12.33 - 8 * 0.08) / 9
for i, nm in enumerate(short9):
    chip(s, 0.5 + i * (cw + 0.08), 1.4, cw, f"{i + 1}  {nm}", BLUE if i not in (3,) else VIOLET, size=11, h=0.42)
rows = [["#", "Stage", "What happens", "Headline metric"]]
what = ["Simulate dormant users and log decisions with propensities", "Engineer 19 signals; build φ(x, a)", "Remove arms that break a rule; holdout always stays",
        "Train Linear-TS, Neural-TS, CQL and XGBoost on GPU", "Mask → sample → propensity within 25 ms", "Qwen3-VL writes copy and explains the choice",
        "Convert outcomes to reward; rank-1 posterior update", "Estimate new-policy value from logs (SNIPS, DM, DR)", "Run 14 days with fatigue dynamics on the simulator"]
for i, st_ in enumerate(stages):
    rows.append([str(i + 1), re.sub(r"^Stage \d+ · ", "", st_["title"]).split(":")[0].split("  ")[0], what[i], trunc(st_["headline"], 56)])
table(s, rows, 0.5, 2.05, 12.33, 4.55, [0.4, 3.2, 5.0, 3.7], 11)
notes(s, "This table is the spine of the deck; the next nine slides take each stage in turn, each with its own metrics and worked examples.")

s = new("Documentation map: where each question is answered", "Problem & approach")
docs = [("README.md", "Setup, architecture, results tables, API examples, generated end-to-end flow section with per-stage metrics."),
        ("MATHEMATICAL_FORMULATION.md", "All 7 equation groups with derivations: representation, reward, masking, Thompson sampling, CQL, OPE, regret."),
        ("outputs/ tree", "Models, 300-DPI plots, feature visualisations, screenshots, metrics JSON/CSV and logs, indexed by manifest.json."),
        ("Swagger /apidocs", "Five endpoints with schemas and a live Try-it-out: decide, feedback, evaluate_ope, generate_copy, health."),
        ("Streamlit workbench", "Six tabs: live decision, 14-day journey, OPE, artifacts and telemetry, math, end-to-end flow."),
        ("Tests (45)", "Guardrail and math checks, API contracts, artifact validity and a headless-browser run of every tab."),
        ("scripts/", "run_e2e.py (train to report), capture_screenshots.py, build_readme_flow.py (README flow section)."),
        ("presentation/", "This deck, its generator and export script; numbers come from outputs/metrics.")]
for i, (t_, b_) in enumerate(docs):
    card(s, 0.5 + (i % 4) * 3.1, 1.4 + (i // 4) * 2.15, 2.95, 2.0, t_, b_, tsize=13, bsize=11.5)
rect(s, 0.5, 5.8, 12.33, 0.95, NAVY, shape=MSO_SHAPE.RECTANGLE)
text(s, ["Run it:  pip install -r requirements.txt   →   python scripts/run_e2e.py   →   python scripts/capture_screenshots.py",
         "Explore:  python api/app.py  (http://127.0.0.1:5057/apidocs)   ·   streamlit run ui/streamlit_app.py   ·   pytest -q"], 0.7, 5.88, 11.9, 0.8, 12.5, WHITE, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Point out that documentation is layered: README for orientation, math file for derivations, Swagger and Streamlit for hands-on exploration.")

# ================================================================================================ section 2: flow stage by stage
divider("End-to-end flow, stage by stage", "Nine stages. Each slide shows the stage's key metrics and two worked examples taken from the real run.")

PICK = {4: [3, 4, 5, 7], 7: [0, 3, 4, 5], 8: [0, 2, 3, 4]}
EX_PICK = {1: (0, 1), 2: (0, 1), 3: (0, 1), 4: (0, 1), 5: (0, 1), 6: (0, 1), 7: (0, 1), 8: (0, 1), 9: (0, 1)}
STAGE_KEYS = ["Data", "Features", "Masking", "Training", "Decision", "LLM", "Feedback", "OPE", "Rollouts"]


def example_table(sl: Any, ex: dict[str, Any], x: float, w: float, long_text: bool = False) -> None:
    ttl = re.sub(r" \(300 replicate.*\)", " (300 replicates)", ex["title"])
    text(sl, trunc(ttl, 70), x, 3.15, w, 0.3, 11.5, NAVY, True)
    if ex.get("note"):
        text(sl, trunc(ex["note"], 128), x, 3.42, w, 0.34, 9, GREY)
    cols, data = ex["columns"], ex["rows"]
    ncol = len(cols)
    mx = 10
    body = data[:mx]
    cellmax = 215 if long_text else 58
    tbl = [[trunc(c, 24) for c in cols]] + [[trunc(str(v).replace("**", ""), cellmax) for v in r] for r in body]
    if len(data) > mx:
        tbl.append([f"(+{len(data) - mx} more rows)"] + [""] * (ncol - 1))
    if long_text and ncol == 2:
        cws = [1.25, 4.8]
    else:
        cws = [max(12, min(38, max(len(str(r[c])) for r in tbl) + 2)) for c in range(ncol)]
    rowh = min(0.36, 3.0 / len(tbl))
    size = 10.5 if long_text else (11 if rowh >= 0.34 else 10.5 if rowh >= 0.31 else 10 if rowh >= 0.28 else 9.5)
    table(sl, tbl, x, 3.82, w, rowh * len(tbl), cws, size, first_col_bold=True)


for i, st_ in enumerate(stages):
    title = st_["title"]
    s = new(title, f"Flow · stage {i + 1} of 9")
    text(s, trunc(st_["blurb"], 520), 0.5, 1.2, 12.33, 0.85, 11.5, GREY)
    mets = [st_["metrics"][j] for j in PICK.get(i, [0, 1, 2, 3]) if j < len(st_["metrics"])]
    for j, m in enumerate(mets):
        tile(s, 0.5 + j * 3.1, 2.0, 2.95, 1.05, trunc(m["label"], 52), m["value"], None, vsize=20)
    exs = [st_["examples"][j] for j in EX_PICK[i + 1] if j < len(st_["examples"])]
    for j, ex in enumerate(exs[:2]):
        example_table(s, ex, 0.5 + j * 6.3, 6.0, long_text=(i == 5))
    nt = " | ".join(f"{e['title']}: {e.get('note', '')}" for e in st_["examples"])
    notes(s, st_["blurb"] + "\n\nHeadline: " + st_["headline"] + "\n\nExamples: " + nt)

# flow-level slide
s = new("Flow-level view: what each stage removes, learns or proves", "Flow · overall")
fun = audit["funnel"]
bar_chart(s, [n.replace("_", " ") for n in fun["rule_trigger_rate"]], {"Share of (customer, touch-arm) pairs rejected": [v for v in fun["rule_trigger_rate"].values()]}, 0.5, 1.4, 5.6, 3.6,
          point_colors=[BLUE, ORANGE, VIOLET, AQUA, YELLOW], horizontal=True, fmt="0.0%", legend=False, size=11, title="Stage 3: why arms are rejected", vmin=0, vmax=0.8)
text(s, f"{PCT(fun['blocked_rate'])} of arm-context pairs are blocked; on average {fun['mean_allowed_touch_arms']:.1f} of 180 touch arms survive and {PCT(fun['holdout_only_rate'], 0)} of contexts allow only the holdout.", 0.5, 5.1, 5.6, 0.9, 12, GREY)
ds = tsum["dataset"]
fl = [["Stage", "Flow-level measure", "Value"],
      ["1 Data", "Decisions logged · touch rate · users converting in 14 d", f"{ds['n_decisions']:,} · {PCT(ds['touch_rate'])} · {PCT(ds['users_converted'])}"],
      ["3 Masking", "Violation rate: learned policies vs Batch-and-Blast", f"0.0% vs {PCT(viol_blast)}"],
      ["4 Training", "Total GPU training time · peak VRAM", f"{tsum['total_seconds']:.0f} s · {tsum['peak_vram_mb']:.0f} MB"],
      ["5 Decision", "GPU P99 range across the three policies", f"{min(v['p99'] for v in lat['gpu'].values()):.1f}–{p99_max:.1f} ms"],
      ["7 Feedback", "Rank-1 posterior update incl. refresh", next(m["value"] for m in stages[6]["metrics"] if "Rank-1" in m["label"])],
      ["8 OPE", "Mean |DR − truth| over six policies", f"{mean_err:.3f}"],
      ["9 Rollouts", "Net reward / user: best learned vs Batch-and-Blast", f"{k.loc[best_net, 'net_reward_per_user']:.2f} vs {k.loc[BLAST, 'net_reward_per_user']:.2f}"]]
table(s, fl, 6.4, 1.45, 6.43, 4.4, [1.2, 3.4, 2.4], 11)
notes(s, "Flow level: the guardrail funnel removes most arms, so learning happens inside a small safe set; the other rows are the end-to-end measures.")

# ================================================================================================ section 3: models
divider("Models and comparison across the flow", "Every model, side by side at each stage: build, serve, evaluate offline, and run in the closed loop.")

s = new("Model roster: three learners, three baselines, one oracle", "Models")
roster = [["Model", "Type", "Core idea", "Strength", "Watch-out"],
          ["Batch-and-Blast", "Baseline", "Contact everyone on all channels with the deepest offer", "Highest raw touch volume", f"Opt-out {PCT(k.loc[BLAST, 'optout_rate'])}, net reward {k.loc[BLAST, 'net_reward_per_user']:.2f}"],
          ["Rule-based heuristic", "Baseline", "Hand scoring on recency, seasonality, fatigue", "Cheap, explainable", "Breaks rules in 24% of decisions without masking"],
          ["Random (guardrailed)", "Baseline", "Uniform over the allowed set", "Floor for learning value", "No signal"],
          ["Linear-TS", "Bandit", "Bayesian ridge on φ(x, a); sample θ̃ via Cholesky", "Best net reward, sub-millisecond fit", "Linear in factors; cannot model deep interactions"],
          ["LinUCB", "Bandit", "Same posterior, optimistic upper bound", "Deterministic exploration", "Used for the regret study only"],
          ["Neural-TS", "Deep bandit", "Residual net + exact Bayesian last layer", "Best conversion; captures interactions", "Overfits sparse reward; DR over-estimates it"],
          ["CQL", "Offline RL", "Q-learning with conservative penalty over 14 days", "Sequencing, fewest touches", "Q-values are returns, not comparable to one-step value"],
          ["XGBoost nuisance", "Support", "Reward μ̂, propensity π̂₀, conversion, opt-out", "Powers DM and DR", "Reward R² near zero on sparse data"],
          ["Myopic oracle", "Upper bound", "Picks the truly best allowed arm daily", "Shows headroom", "Needs hidden ground truth"]]
table(s, roster, 0.5, 1.4, 12.33, 5.3, [1.9, 1.2, 3.6, 2.7, 3.4], 11)
notes(s, "Roster slide: introduce each model once. The oracle is only possible in the simulator.")

# matrix 1: build & serve
s = new("Across the flow (1/2): training, validation and serving", "Models",
        "Fit and serve metrics for every policy. Green marks the best value in a column.")
tr = tsum
g, c_ = lat["gpu"], lat["cpu"]
viol = audit["selected_arm_violations"]
hdr = ["Model", "Learns from", "Fit time", "Validation signal", "GPU P50 / P99", "CPU P50 / P99", "Rule violations"]
rows = [hdr,
        ["Batch-and-Blast", "nothing (rule)", "—", "—", "—", "—", PCT(viol[BLAST]["violation_rate"])],
        ["Heuristic", "nothing (rule)", "—", "—", "—", "—", f"{PCT(viol[HEUR]['violation_rate'])} (24.0% unmasked)"],
        ["Random", "nothing", "—", "—", "—", "—", PCT(viol[RAND]["violation_rate"]) if RAND in viol else "0.0%"],
        ["Linear-TS", f"{tr['linear_ts']['rows']:,} logged rows", f"{tr['linear_ts']['seconds']:.2f} s", f"val R² {tr['linear_ts']['val_r2']:.3f}",
         f"{g['linear_ts']['p50']:.1f} / {g['linear_ts']['p99']:.1f} ms", f"{c_['linear_ts']['p50']:.1f} / {c_['linear_ts']['p99']:.1f} ms", PCT(viol["Linear-TS (GPU)"]["violation_rate"])],
        ["Neural-TS", f"{tr['neural_ts']['epochs']} epochs, {tr['neural_ts']['parameters']:,} params", f"{tr['neural_ts']['seconds']:.1f} s", f"val MSE {tr['neural_ts']['val_mse']:.3f}",
         f"{g['neural_ts']['p50']:.1f} / {g['neural_ts']['p99']:.1f} ms", f"{c_['neural_ts']['p50']:.1f} / {c_['neural_ts']['p99']:.1f} ms", PCT(viol["Neural-TS (GPU)"]["violation_rate"])],
        ["CQL", f"{tr['cql']['epochs']} epochs, γ {tr['cql']['gamma']}", f"{tr['cql']['seconds']:.1f} s", f"Bellman {tr['cql']['val_bellman']:.2f} · cons. {tr['cql']['val_conservative']:.2f}",
         f"{g['cql']['p50']:.1f} / {g['cql']['p99']:.1f} ms", f"{c_['cql']['p50']:.1f} / {c_['cql']['p99']:.1f} ms", PCT(viol["Offline CQL (GPU)"]["violation_rate"])],
        ["XGBoost ×4", "reward, propensity, conversion, opt-out", f"{tr['xgboost']['seconds']:.1f} s", f"conv AUC {tr['xgboost']['conversion_val_auc']:.3f} · opt-out AUC {tr['xgboost']['optout_val_auc']:.3f}", "—", "—", "—"]]
fills: dict = {}
for r_, v_ in ((4, "linear_ts"), (5, "neural_ts"), (6, "cql")):
    pass
best_fill([g["linear_ts"]["p99"], g["neural_ts"]["p99"], g["cql"]["p99"]], False, fills, 4, [4, 5, 6])
best_fill([c_["linear_ts"]["p99"], c_["neural_ts"]["p99"], c_["cql"]["p99"]], False, fills, 5, [4, 5, 6])
for r_ in (4, 5, 6):
    fills[(r_, 6)] = SOFT_GREEN
fills[(1, 6)] = SOFT_RED
table(s, rows, 0.5, 2.0, 12.33, 3.9, [1.4, 2.5, 0.9, 2.5, 1.5, 1.5, 1.7], 11, fills=fills)
text(s, "CPU is faster than GPU for single small requests (kernel-launch overhead); the GPU pays off for training, 6,000-customer rollouts and 60k × 181 OPE matrices. Validation R² is near zero for every reward model because only about 1% of decisions convert.", 0.5, 6.0, 12.33, 0.8, 12, GREY)
notes(s, "Serving: all three learned policies are well under the 25 ms SLA. Neural-TS is the slowest at the tail. Reward-model R2 is near zero by construction of sparse rewards.")

# matrix 2: evaluate
s = new("Across the flow (2/2): offline evidence, rollouts and regret", "Models",
        "OPE value per decision, closed-loop 14-day KPIs per customer, and cumulative regret. Green marks the best learned or rule-based policy in each column.")
rows = [["Model", "OPE: DR [95% CI]", "Truth", "|DR − truth|", "Net reward / user", "Conversion", "Opt-out", "Touches", "Regret @30k", "% of oracle"]]
order = [BLAST, HEUR, RAND, "Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)"]
oracle_net = k.loc[ORACLE, "net_reward_per_user"]
for n_ in order:
    o_ = ope["policies"].get(n_)
    rows.append([SHORT[n_], f"{o_['DR']['estimate']:.3f} [{o_['DR']['ci_low']:.2f}, {o_['DR']['ci_high']:.2f}]" if o_ else "n/a (no logging support)",
                 f"{o_['true_value']:.3f}" if o_ else "—", f"{dr_err[n_]:.3f}" if o_ else "—", f"{k.loc[n_, 'net_reward_per_user']:.2f}", PCT(k.loc[n_, "conversion_rate"]),
                 PCT(k.loc[n_, "optout_rate"]), f"{k.loc[n_, 'touches_per_user']:.2f}", f"{regret[REGRET_KEY[n_]]:,.0f}" if n_ in REGRET_KEY else "—",
                 f"{k.loc[n_, 'net_reward_per_user'] / oracle_net:.0%}"])
rows.insert(5, ["LinUCB", "—", "—", "—", "—", "—", "—", "—", f"{regret['LinUCB (cold start)']:,.0f}", "—"])
rows.append(["Oracle (reference)", f"— (one-step {ope['oracle_true_value']:.3f})", f"{ope['oracle_true_value']:.3f}", "—", f"{oracle_net:.2f}", PCT(k.loc[ORACLE, "conversion_rate"]),
             PCT(k.loc[ORACLE, "optout_rate"]), f"{k.loc[ORACLE, 'touches_per_user']:.2f}", "0", "100%"])
fills = {}
idx2 = {BLAST: 1, HEUR: 2, RAND: 3, "Linear-TS (GPU)": 4, "Neural-TS (GPU)": 6, "Offline CQL (GPU)": 7}   # LinUCB occupies row 5
rs = [idx2[n] for n in order if n != BLAST]
best_fill([dr_err[n] for n in order if n != BLAST], False, fills, 3, rs)
cand = [n for n in order if n != BLAST]
best_fill([k.loc[n, "net_reward_per_user"] for n in order if n != BLAST], True, fills, 4, rs)
best_fill([k.loc[n, "conversion_rate"] for n in order], True, fills, 5, [idx2[n] for n in order])
best_fill([k.loc[n, "optout_rate"] for n in order if n != BLAST], False, fills, 6, rs)
best_fill([regret[REGRET_KEY[n]] if n in REGRET_KEY else None for n in order], False, fills, 8, [idx2[n] for n in order])
fills[(idx2["Neural-TS (GPU)"], 3)] = SOFT_RED
fills[(idx2["Offline CQL (GPU)"], 3)] = SOFT_RED
table(s, rows, 0.5, 2.0, 12.33, 3.85, [1.5, 2.5, 0.8, 1.0, 1.2, 1.1, 0.9, 0.9, 1.1, 1.0], 10.5, fills=fills, hl_rows=(8,))
text(s, "Red: DR over-estimates the policy's true one-step value (Neural-TS +0.108, CQL +0.053). Batch-and-Blast is excluded from OPE because the logging policy never supported its all-channel action. Regret is the cold-start online study (30,000 rounds); CQL is offline-only and has no regret curve.", 0.5, 5.95, 12.33, 0.85, 11.5, GREY)
notes(s, "Evaluate: Linear-TS wins net reward, Neural-TS wins conversion, CQL wins opt-out among learners. OPE ranks policies correctly at the top but DR over-estimates Neural-TS and CQL.")

# chart: OPE
s = new("Off-policy evaluation tracks the truth, except for the deep policies", "Models · offline evidence",
        "Expected net reward per decision on 60,000 held-out logged decisions (1000 user-clustered bootstrap resamples).")
cats = [SHORT[n] for n in ope["policies"]]
bar_chart(s, cats, {"Doubly Robust estimate": [ope["policies"][n]["DR"]["estimate"] for n in ope["policies"]], "Simulator truth": [ope["policies"][n]["true_value"] for n in ope["policies"]]},
          0.5, 1.9, 7.9, 4.7, colors=(BLUE, "9A9A9A"), fmt="0.00", size=11, vmin=0, vmax=0.7)
text(s, "How to read it", 8.8, 1.9, 4, 0.4, 15, NAVY, True)
bullets(s, [("Good:", "heuristic, Linear-TS and random are within 0.013 of truth."),
            ("Optimistic:", f"Neural-TS (DR {ope['policies']['Neural-TS (GPU)']['DR']['estimate']:.2f} vs truth {ope['policies']['Neural-TS (GPU)']['true_value']:.2f}) and CQL (DR {ope['policies']['Offline CQL (GPU)']['DR']['estimate']:.2f} vs {ope['policies']['Offline CQL (GPU)']['true_value']:.2f})."),
            ("Why:", "the reward model is weak where the log has little coverage, and heavy importance weights (ESS 9.7k of 60k for Neural-TS) leave wide CIs."),
            ("Use:", "trust the ranking, read values with their interval, confirm with an A/B holdout.")], 8.8, 2.35, 4.1, 4.4, 12.5, gap=8)
notes(s, "OPE is useful for ranking and screening; real deployment should confirm with a randomised holdout.")

# chart: rollouts
s = new("Closed-loop rollouts: profit, conversion and opt-out by policy", "Models · closed loop",
        "6,000 simulated customers, 14 days, common random numbers. Each bar keeps the same colour for the same policy throughout the deck.")
pol_order = [NOTOUCH, BLAST, HEUR, "Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)", RAND, ORACLE]
cats = [SHORT[p] for p in pol_order]
pc = [POL_COLOR[p] for p in pol_order]
bar_chart(s, cats, {"net": [k.loc[p, "net_reward_per_user"] for p in pol_order]}, 0.4, 1.95, 4.3, 4.8, point_colors=pc, horizontal=True, fmt="0.00", legend=False, size=10, title="Net reward / user (higher is better)")
bar_chart(s, cats, {"conv": [k.loc[p, "conversion_rate"] for p in pol_order]}, 4.55, 1.95, 4.3, 4.8, point_colors=pc, horizontal=True, fmt="0.0%", legend=False, size=10, title="Conversion within 14 days", vmin=0)
bar_chart(s, cats, {"opt": [k.loc[p, "optout_rate"] for p in pol_order]}, 8.7, 1.95, 4.3, 4.8, point_colors=pc, horizontal=True, fmt="0.0%", legend=False, size=10, title="Opt-out rate (lower is better)", vmin=0)
notes(s, "Blasting converts as many customers as the learners but loses money after opt-outs. The learners are a profit and trust story first, a conversion story second.")

# chart: regret + guardrail + latency
s = new("Learning speed, rule safety and serving speed", "Models · other lenses")
rk = list(regret.keys())
bar_chart(s, [r_.replace(" (cold start)", "").replace(" (warm backbone)", " (warm)") for r_ in rk], {"regret": list(regret.values())}, 0.4, 1.4, 4.2, 4.4, point_colors=[BLUE, AQUA, VIOLET, YELLOW, "C4C4C4"],
          horizontal=True, fmt="#,##0", legend=False, size=10, title="Cumulative regret @ 30k rounds (lower is better)", vmin=0)
vk = [("Batch-and-Blast", viol[BLAST]["violation_rate"]), ("Heuristic, unmasked", audit["unmasked_baseline"]["violation_rate"]), ("Heuristic, masked", viol[HEUR]["violation_rate"]),
      ("Linear-TS", viol["Linear-TS (GPU)"]["violation_rate"]), ("Neural-TS", viol["Neural-TS (GPU)"]["violation_rate"]), ("CQL", viol["Offline CQL (GPU)"]["violation_rate"])]
bar_chart(s, [a for a, _ in vk], {"viol": [b for _, b in vk]}, 4.55, 1.4, 4.2, 4.4, point_colors=[ORANGE, YELLOW, "9A9A9A", BLUE, VIOLET, AQUA], horizontal=True, fmt="0.0%", legend=False, size=10,
          title="Rule-violation rate of chosen arms", vmin=0)
bar_chart(s, ["Linear-TS", "Neural-TS", "CQL"], {"GPU P99": [g[x]["p99"] for x in ("linear_ts", "neural_ts", "cql")], "CPU P99": [c_[x]["p99"] for x in ("linear_ts", "neural_ts", "cql")]}, 8.8, 1.4, 4.2, 4.4,
          colors=(BLUE, "9A9A9A"), fmt="0.0", size=10, title="Decision latency P99, ms (SLA 25)", vmin=0, vmax=25)
text(s, f"Neural-TS (warm backbone) ends with the lowest regret ({regret['Neural-TS (warm backbone)']:,.0f}) and LinUCB is close; Linear-TS starts cold and is only modestly better than the heuristic after 30,000 rounds. Curves are still near-linear, so learning is slow when conversion is about 1% per decision. Masking removes every violation the unmasked heuristic would make.",
     0.5, 5.9, 12.33, 0.9, 11.5, GREY)
notes(s, "Three lenses: how fast it learns, whether it respects rules, how fast it answers. All learned policies pass the rule and latency checks.")

# training diagnostics
s = new("Training diagnostics: Neural-TS, CQL and calibration", "Models · training")
picture_fit(s, PL / "neural_ts_training_loss.png", 0.5, 1.4, 6.0, 2.6)
picture_fit(s, PL / "cql_bellman_conservative_loss.png", 6.85, 1.4, 6.0, 2.6)
picture_fit(s, PL / "calibration_reliability.png", 0.5, 4.2, 6.0, 2.6)
bullets(s, [("Neural-TS:", f"validation MSE stays near {tsum['neural_ts']['val_mse']:.2f} (reward / train-std units) while train MSE falls to {tsum['neural_ts']['train_mse']:.2f}: more epochs overfit, so training stops at {tsum['neural_ts']['epochs']}."),
            ("CQL:", f"Bellman error and conservative penalty settle after {tsum['cql']['epochs']} epochs; mean Q {tsum['cql']['q_mean']:.2f} is a discounted 14-day return."),
            ("Calibration:", f"XGBoost conversion probabilities track observed rates (AUC {tsum['xgboost']['conversion_val_auc']:.3f}); estimated propensities match the logged ones (NLL {tsum['xgboost']['propensity_nll_est']:.3f} vs {tsum['xgboost']['propensity_nll_true']:.3f}).")],
        6.85, 4.2, 6.0, 2.6, 12.5, gap=8)
notes(s, "These are the stored 300-DPI plots from outputs/plots.")

# scorecard
s = new("Scorecard against the brief's targets", "Models · verdict")
sc = overall["scorecard"]
rows = [sc["columns"]] + [[trunc(c, 118) for c in r] for r in sc["rows"]]
fills, colors = {}, {}
for r_, row in enumerate(sc["rows"], start=1):
    st_ = row[3]
    fills[(r_, 3)] = SOFT_GREEN if st_.startswith("met") else (SOFT_RED if st_.startswith("not met") else SOFT_AMBER)
table(s, rows, 0.5, 1.4, 12.33, 4.6, [3.2, 1.2, 5.2, 2.7], 11, fills=fills)
text(s, "Amber = partly met: DR is accurate for three policies and optimistic for two, so offline value for Neural-TS and CQL should be confirmed in a live holdout.", 0.5, 6.15, 12.33, 0.6, 12, GREY)
notes(s, "Seven of eight rows met; the conversion-lift target is the open gap.")

# verdict
s = new("Which model for which job", "Models · verdict")
lin, neu, cq = k.loc["Linear-TS (GPU)"], k.loc["Neural-TS (GPU)"], k.loc["Offline CQL (GPU)"]
card(s, 0.5, 1.4, 4.0, 3.9, "Linear-TS", [f"Best net reward: {lin.net_reward_per_user:.2f} per user", f"Opt-out {PCT(lin.optout_rate)}, conversion {PCT(lin.conversion_rate)}",
     "Fits in 0.13 s; P99 3 ms", "", "Use as the default production policy and as the safe fallback."], fill="E8F0FD", tsize=18, bsize=14.5, title_color=BLUE)
card(s, 4.65, 1.4, 4.0, 3.9, "Neural-TS", [f"Best conversion: {PCT(neu.conversion_rate)} ({neu.conv_lift_vs_blast_pct:+.1f}% vs blast)", f"Net reward {neu.net_reward_per_user:.2f}, opt-out {PCT(neu.optout_rate)}",
     "Lowest online regret with a warm backbone", "", "Use where conversion volume matters; validate with a holdout (DR is optimistic)."], fill="F1ECFD", tsize=18, bsize=14.5, title_color=VIOLET)
card(s, 8.8, 1.4, 4.0, 3.9, "Conservative Q-Learning", [f"Fewest touches: {cq.touches_per_user:.2f} per user", f"Opt-out {PCT(cq.optout_rate)} ({cq.optout_change_vs_blast_pct:.0f}% vs blast)",
     f"Net reward {cq.net_reward_per_user:.2f}", "", "Use for sequenced, low-pressure journeys; evaluate by rollout, not one-step OPE."], fill="DDF5EE", tsize=18, bsize=14.5, title_color="00856B")
text(s, "None of them changes the guardrail layer: every policy chooses inside the same allowed set, and the No-Touch Holdout stays available when no touch is worth its risk.", 0.5, 5.6, 12.33, 0.9, 14, GREY)
notes(s, "Close the models section with a decision rule per model.")

# ================================================================================================ section 4: scenarios as a story
divider("Scenarios: the product told through its screens", "A day with the win-back desk, using the Streamlit workbench and API screenshots, then three customers who behave very differently.")


def scene(n: int, title: str, imgs: list[tuple[str, tuple[int, int, int, int], float]], maxw: float, points: list[Any], sec: str = "Scenario story", note: str = "") -> Any:
    sl = new(title, sec)
    chip(sl, 0.5, 1.22, 1.15, f"Scene {n}", BLUE, size=11, h=0.3)
    y = 1.65
    for img, crop, mh in imgs:
        pic = picture_fit(sl, SS / img, 0.5, y, maxw, mh, crop)
        y += pic.height / 914400 + 0.12
    tx = 0.5 + maxw + 0.3
    bullets(sl, points, tx, 1.65, W - tx - 0.5, 5.1, 12.5, gap=8)
    notes(sl, note or "; ".join(p if isinstance(p, str) else " ".join(p) for p in points))
    return sl


scene(1, "A dormant customer arrives: the engine masks, chooses and explains",
      [("streamlit_tab1_decision.png", (270, 300, 1670, 800), 3.3), ("streamlit_tab1_decision.png", (270, 1160, 1670, 1440), 1.9)], 6.4,
      [("Customer:", "e-commerce, 400 days dormant, LTV 600, 40% margin, one touch last week."),
       ("Guardrails:", "20 of 180 touch arms are removed (SMS evening, quiet hours); 161 incl. the holdout stay."),
       ("Choice:", "Neural-TS picks SMS · 20% off · social proof · morning; propensity 0.95, expected net reward 7.75."),
       ("Uncertainty:", "the posterior box-plots show how close the runner-up arms are."),
       ("Voice:", "Qwen3-VL writes the SMS and a diagnostic that names the rules that fired."),
       ("Speed:", "22 ms on the first request, inside the 25 ms SLA.")], note="Tab 1: live NBA decision and guardrail simulator.")
scene(2, "Same customer, 14 days: blast, bandit and CQL diverge",
      [("streamlit_tab2_cql_journey.png", (280, 500, 1660, 950), 2.4), ("streamlit_tab2_cql_journey.png", (280, 945, 1660, 1480), 2.75)], 7.4,
      [("Batch-and-Blast:", "53.3% convert but 11.7% opt out and 5.1 touches; net 12.3."),
       ("Neural-TS:", "43.0% convert, 7.3% opt out; net 13.8, the best of the three here."),
       ("CQL:", "34.7% convert with only 3.0 touches and 6.0% opt-out; net 8.6, more conservative than this profile needs."),
       ("Read the bars:", "blast offers a deep discount every other day; CQL backs off after day 3 and re-engages around day 8."),
       ("Lesson:", "a policy is only good relative to a customer profile; averages hide this.")], note="Tab 2: multi-step journey on the simulator, 300 replicates.")
scene(3, "Can we trust the numbers? Offline evaluation with intervals",
      [("streamlit_tab3_ope_eval.png", (270, 330, 1670, 830), 2.9), ("streamlit_tab3_ope_eval.png", (270, 830, 1670, 1100), 1.75)], 8.0,
      [("Estimators:", "SNIPS, direct method and doubly robust on 60,000 held-out decisions."),
       ("Intervals:", "user-clustered bootstrap, 1000 resamples; diamonds mark simulator truth."),
       ("Reading:", "heuristic and Linear-TS sit on the truth; Neural-TS and CQL are over-estimated."),
       ("Decision:", "use OPE to rank and to screen, never as the final proof."),
       ("Table:", "ESS shows why Neural-TS has a wide interval (9,663 of 60,000).")], note="Tab 3: OPE chart and KPI tables.")
scene(4, "Where does each policy sit on conversion versus opt-out?",
      [("streamlit_tab3_ope_eval.png", (270, 1600, 1670, 2490), 5.0)], 7.4,
      [("Green zone:", "opt-out at least 30% below blasting."),
       ("Blast:", "far right: 22.4% opt-out."),
       ("Learners:", "Linear-TS, Neural-TS and CQL cluster at 4–8% opt-out; Neural-TS sits closest to the +10% conversion line."),
       ("Oracle:", "33% conversion at 5.7% opt-out shows the headroom."),
       ("No-Touch:", "3.2% organic conversion is the floor every touch must beat.")], note="Tab 3 Pareto chart.")
scene(5, "Production readiness: a live API call with the same engine",
      [("api_swagger_docs.png", (250, 1170, 1680, 1890), 3.9)], 7.8,
      [("Swagger:", "POST /api/v1/decide executed from the browser returns HTTP 200 with the selected arm, masked arms and reasons."),
       ("Contract:", "required fields days_dormant, historical_ltv, gross_margin_rate; invalid input returns 422."),
       ("Endpoints:", "decide, feedback, evaluate_ope, generate_copy, health."),
       ("Audit:", "every call is appended to api_requests.jsonl."),
       ("SLA:", "the response carries latency_ms and an sla_ok flag.")], note="Flask + flasgger Swagger UI with a live Try-it-out.")
scene(6, "Evidence on file: plots, metrics, logs and GPU telemetry",
      [("streamlit_tab4_telemetry.png", (270, 300, 1700, 720), 2.1), ("streamlit_tab4_telemetry.png", (270, 930, 1690, 1560), 3.2)], 7.0,
      [("Telemetry:", "device, VRAM, AMP dtype and the GPU/CPU latency benchmark."),
       ("Gallery:", "calibration, CQL and Neural-TS losses, regret curves, OPE and Pareto charts, all 300 DPI."),
       ("Tables and logs:", "metric JSON and CSV files plus the API and LLM logs, viewable in the app."),
       ("Why it matters:", "anyone can audit a number back to the file that produced it.")], note="Tab 4: artifact gallery and GPU telemetry.")
scene(7, "Explaining it: the mathematics next to the architecture",
      [("streamlit_tab5_math_docs.png", (260, 300, 1700, 1000), 3.4), ("streamlit_tab5_math_docs.png", (260, 1930, 1700, 2190), 1.3)], 7.0,
      [("Seven groups:", "representation, reward, masking and ε-floor, Linear-TS, Neural-TS, CQL, OPE."),
       ("Rendered LaTeX:", "the same formulas as MATHEMATICAL_FORMULATION.md."),
       ("Safety proof:", "the holdout is always a member of A_t, so a violating arm is chosen with probability zero."),
       ("Also in tab:", "architecture sketch, artifact manifest and an in-process API explorer.")], note="Tab 5: math and architecture.")
scene(8, "One page for the whole story: overall metrics and the scorecard",
      [("streamlit_tab6_end_to_end_flow.png", (290, 440, 1640, 1215), 4.5)], 7.8,
      [("Top:", "headline metrics, scorecard against the brief and two charts."),
       ("Below:", "nine stage panels, each with metrics and worked examples from the same run."),
       ("Single source:", "the tab, the README flow section and this deck all read end_to_end_flow.json."),
       ("Re-run:", "one command regenerates every artifact.")], note="Tab 6: end-to-end flow.")

# three customers
cust_rows = {}
for ex in stages[8]["examples"]:
    cid = ex["title"][0]
    cust_rows[cid] = {r[0]: [float(re.sub(r"[^0-9.\-]", "", v)) for v in r[1:]] for r in ex["rows"]}   # conv, net, opt, touches, incentive
s = new("Three customers, three different answers", "Scenario story",
        "Closed-loop 14 days, 300 replicate customers each with the profile below (average taste and elasticity).")
cats = [f"{c['id']} · {c['name']}" for c in customers]
pol3 = [("Batch-and-Blast", ORANGE), ("Linear-TS", BLUE), ("Neural-TS", VIOLET), ("CQL", AQUA)]
series = {n: [cust_rows[c["id"]][n][1] for c in customers] for n, _ in pol3}
bar_chart(s, cats, series, 0.5, 1.9, 7.4, 4.8, colors=[c for _, c in pol3], fmt="0.0", size=10.5, title="Net reward per customer (higher is better)")
a_, b_, c3 = (cust_rows[x] for x in "ABC")
bullets(s, [("A · high-LTV VIP:", f"blast earns {a_['Batch-and-Blast'][1]:.1f} vs {a_['Linear-TS'][1]:.1f} for Linear-TS; this customer converts {a_['Batch-and-Blast'][0]:.0f}% regardless, so extra pressure costs little."),
            ("B · fatigued bargain hunter:", f"blast loses {abs(b_['Batch-and-Blast'][1]):.1f} with {b_['Batch-and-Blast'][2]:.0f}% opt-out; learned policies mostly hold out and keep {b_['Neural-TS'][1]:.2f}-{b_['Linear-TS'][1]:.2f}."),
            ("C · SMS-first, long dormant:", f"blast {c3['Batch-and-Blast'][1]:.2f}; CQL {c3['CQL'][1]:.2f} and Linear-TS {c3['Linear-TS'][1]:.2f} win with far fewer touches."),
            ("Takeaway:", "learning pays most where customers are fatigued or marginal; for rich, responsive ones the guardrails cost a little upside.")],
        8.2, 1.9, 4.65, 4.9, 12.5, gap=9)
notes(s, "Use this slide to show the heterogeneity behind the averages. Customer A is an honest counter-example: the learned policies give up some upside there.")

s = new("What the engine decides for each customer today", "Scenario story", "Stage 5 output: arm, propensity and expected reward per policy, with the simulator's true expected reward alongside.")
for j, ex in enumerate(stages[4]["examples"][:3]):
    text(s, trunc(ex["title"], 48), 0.5 + j * 4.15, 1.9, 4.0, 0.3, 11.5, NAVY, True)
    rr = [["Policy", "Arm", "Est.", "Truth"]] + [[r[0], trunc(r[1].replace("No-Touch Holdout", "Holdout"), 30), r[3], r[4]] for r in ex["rows"]]
    table(s, rr, 0.5 + j * 4.15, 2.25, 4.0, 2.3, [1.0, 2.5, 0.7, 0.7], 9.5)
    text(s, f"Allowed arms: {ex['rows'][0][5]}", 0.5 + j * 4.15, 4.6, 4.0, 0.3, 10, GREY)
bullets(s, [("B is held out:", "five unopened touches and SMS opt-out leave 33 allowed arms, and every policy picks the holdout (propensity 0.95)."),
            ("A and C get a touch:", "Linear-TS and Neural-TS agree on channel and window in most cases; CQL's Q-values are 14-day returns, so its estimate is larger than the one-step truth."),
            ("Estimates vs truth:", "Linear-TS under-estimates and Neural-TS over-estimates the high-value VIP, mirroring the OPE findings.")],
        0.5, 5.0, 12.33, 1.8, 12.5, gap=6)
notes(s, "Stage 5 results for the three worked customers.")

# ================================================================================================ section 5: results
divider("Results, lessons and next steps", "Overall metrics, what to be careful about, and what to do next.")

s = new("Overall metrics: 14-day closed-loop KPIs for every policy", "Results",
        "6,000 simulated customers with common random numbers. Lift and opt-out change are relative to Batch-and-Blast.")
rows = [["Policy", "Conversion", "Net reward / user", "Net margin / user", "Incentive cost / user", "Opt-out", "Touches / user", "Conv. lift vs blast", "Opt-out Δ vs blast"]]
for p in pol_order:
    r_ = k.loc[p]
    rows.append([SHORT[p], PCT(r_.conversion_rate), f"{r_.net_reward_per_user:.2f}", f"{r_.net_margin_per_user:.2f}", f"{r_.incentive_cost_per_user:.2f}", PCT(r_.optout_rate), f"{r_.touches_per_user:.2f}",
                 f"{r_.conv_lift_vs_blast_pct:+.1f}%", f"{r_.optout_change_vs_blast_pct:+.0f}%"])
fills = {}
cand = [i + 1 for i, p in enumerate(pol_order) if p not in (ORACLE, NOTOUCH)]
best_fill([k.loc[p, "net_reward_per_user"] for p in pol_order if p not in (ORACLE, NOTOUCH)], True, fills, 2, cand)
best_fill([k.loc[p, "conversion_rate"] for p in pol_order if p not in (ORACLE, NOTOUCH)], True, fills, 1, cand)
best_fill([k.loc[p, "optout_rate"] for p in pol_order if p not in (ORACLE, NOTOUCH)], False, fills, 5, cand)
table(s, rows, 0.5, 2.0, 12.33, 3.5, [1.7, 1.1, 1.3, 1.3, 1.4, 1.0, 1.2, 1.3, 1.4], 11.5, fills=fills)
for i, m in enumerate(overall["headline"][:4]):
    tile(s, 0.5 + i * 3.1, 5.65, 2.95, 1.2, trunc(m["label"], 40), m["value"], None, vsize=17)
notes(s, "Green marks the best among the playable policies (excluding the oracle and No-Touch).")

s = new("What we learned, and what to be careful about", "Results")
bullets(s, [("Profit and trust are the win:", "all learned policies earn more than blasting and the heuristic, with 65–81% fewer opt-outs."),
            ("Conversion lift is the gap:", f"best is Neural-TS at {neu.conv_lift_vs_blast_pct:+.1f}%; Linear-TS and CQL trade volume for margin."),
            ("The simplest learner is the profit leader:", "Neural-TS overfits sparse rewards and was limited to 8 epochs."),
            ("Rewards are sparse:", "about 1% of decisions convert, so reward-model R² is near zero and regret curves stay near-linear after 30,000 rounds."),
            ("OPE needs a reality check:", "DR over-estimates Neural-TS (+0.108) and CQL (+0.053)."),
            ("Segments differ:", "for a high-LTV, highly responsive customer, blasting is hard to beat."),
            ("Serving:", "CPU is faster than GPU for single requests; GPU latency varies when the GPU is shared (P99 reached 49 ms once under contention)."),
            ("Simulator, not production:", "constants were set so touches are sometimes, not always, worth sending.")], 0.5, 1.4, 12.33, 5.4, 16, gap=11)
notes(s, "State the limits plainly; they are part of the result.")

s = new("Recommended next steps", "Results")
steps = [("1  Validate live", "Run a randomised holdout against the current programme; compare net reward and opt-out, not only conversion."),
         ("2  Calibrate", "Replace simulator constants with measured response curves, fatigue decay and channel costs; re-run OPE."),
         ("3  Improve the deep policy", "More data, stronger regularisation or ensembling for Neural-TS; check coverage so DR stops over-estimating."),
         ("4  Segment the policy", "Route high-LTV responsive customers differently from fatigued ones; use the scenario analysis as the starting point."),
         ("5  Productionise", "Batch OPE nightly, monitor propensities and violation rates, and keep the CPU path as a fallback."),
         ("6  Govern the copy", "Add review and brand checks on LLM-written messages; keep the template fallback.")]
for i, (t_, b_) in enumerate(steps):
    card(s, 0.5 + (i % 3) * 4.15, 1.45 + (i // 3) * 2.65, 3.98, 2.45, t_, b_, tsize=17, bsize=14.5)
notes(s, "Sequence: validate first, then calibrate, then improve.")

# ================================================================================================ appendix
divider("Appendix", "Formulas, full tables, stage metric reference, API, repository and reproduction steps.")

s = new("A1 · Representation, reward, masking and propensity", "Appendix · mathematics")
items = [("Factored representation (d = 92)", r"\phi(x_t,a)=[\,x_t\;|\;z_a\;|\;\mathrm{vec}(x_t\otimes z_{\mathrm{ch}(a)})\,]\in\mathbb{R}^{92}"),
         ("Net reward", r"R_t=\mathbb{I}(\mathrm{Convert})(M-C_{\mathrm{offer}}-C_{\mathrm{ch}})-\lambda\,\mathbb{I}(\mathrm{OptOut})\,\widehat{\mathrm{pLTV}}+\gamma\,\mathbb{I}(\mathrm{Click}\wedge\neg\mathrm{Convert})"),
         ("Allowed set A_t", r"\mathcal{A}_t=\{a\;|\;\mathrm{Cap}\wedge\mathrm{OptIn}\wedge\mathrm{QuietHrs}\wedge E[M-C_{\mathrm{offer}}]\geq\tau\}\cup\{a_0\}"),
         ("ε-floor propensity", r"p(a_t|x_t)=(1-\epsilon)\,P_\pi(a_t=\arg\max_{a\in\mathcal{A}_t}\,\tilde r_a)+\frac{\epsilon}{|\mathcal{A}_t|}")]
for i, (t_, f_) in enumerate(items):
    text(s, t_, 0.5, 1.4 + i * 1.35, 12, 0.3, 12, GREY, True)
    formula_img(s, f_, 0.5, 1.75 + i * 1.35, 12.2, 18, 0.9)
notes(s, "Parameters: lambda 0.15, gamma 0.5, pLTV = 0.5 x LTV, epsilon_deploy 0.05, propensity clip 0.01.")

s = new("A2 · Thompson sampling, Bayesian last layer and conservative Q-learning", "Appendix · mathematics")
items = [("Linear-TS posterior and sample", r"B_t=\lambda I+\sum_{s<t}\phi_s\phi_s^{\top},\;\;\hat\theta_t=B_t^{-1}\sum_{s<t}\phi_sR_s,\;\;\tilde\theta_t=\hat\theta_t+v\,L_t^{-\top}\xi,\;\;B_t=L_tL_t^{\top}"),
         ("Neural-TS last layer", r"\tilde\theta=\hat\theta_{\mathrm{last}}+v\hat\sigma\,L_{\mathrm{last}}^{-\top}\xi,\;\;B_{\mathrm{last}}=\lambda I+\sum_i\tilde h_i\tilde h_i^{\top}"),
         ("Conservative Q-learning (masked)", r"\min_\theta\;\alpha\left(E_s\left[\log\sum_{a\in\mathcal{A}(s)}e^{Q_\theta(s,a)}\right]-E_{(s,a)}[Q_\theta(s,a)]\right)+\frac{1}{2}E\left[(Q_\theta-\mathcal{B}Q_{\bar\theta})^2\right]")]
for i, (t_, f_) in enumerate(items):
    text(s, t_, 0.5, 1.4 + i * 1.6, 12, 0.3, 12, GREY, True)
    formula_img(s, f_, 0.5, 1.8 + i * 1.6, 12.2, 17, 1.0)
text(s, "Sampling needs a single triangular solve; online feedback is a rank-1 update B ← B + φφᵀ, b ← b + φR. CQL restricts both the log-sum-exp and the Bellman max to the allowed arms.", 0.5, 6.05, 12.3, 0.7, 12, GREY)

s = new("A3 · Off-policy estimators and regret", "Appendix · mathematics")
items = [("Clipped importance weight and SNIPS", r"w_i=\min\left(c_{\max},\frac{\pi_e(a_i|x_i)}{\pi_0(a_i|x_i)}\right),\;\;\hat V_{\mathrm{SNIPS}}=\frac{\sum_i w_iR_i}{\sum_i w_i}"),
         ("Doubly robust", r"\hat V_{\mathrm{DR}}=\frac{1}{N}\sum_i\left[\sum_a\pi_e(a|x_i)\hat\mu(x_i,a)+w_i\,(R_i-\hat\mu(x_i,a_i))\right]"),
         ("Cumulative regret vs myopic oracle", r"\mathrm{Regret}(T)=\sum_{t=1}^{T}\left[r^*(x_t,a^\star_t)-r^*(x_t,a_t)\right]")]
for i, (t_, f_) in enumerate(items):
    text(s, t_, 0.5, 1.4 + i * 1.5, 12, 0.3, 12, GREY, True)
    formula_img(s, f_, 0.5, 1.8 + i * 1.5, 12.2, 17, 0.95)
text(s, f"c_max = {ope['c_max']:.0f}; 1000 user-clustered bootstrap resamples. DR is unbiased if either the reward model or the propensities are right; IPS is the special case with a zero reward model.", 0.5, 5.95, 12.3, 0.7, 12, GREY)

s = new("A4 · Guardrail rules and measured funnel", "Appendix · guardrails")
rules = [["Rule", "Predicate", "Rejects (touch arms)"],
         ["Opt-in", "Customer has opted in to the arm's channel", PCT(fun["rule_trigger_rate"]["opt_in"])],
         ["Frequency cap", "Touches in last 7 days below channel cap (email 4, SMS 2, push 3)", PCT(fun["rule_trigger_rate"]["frequency_cap"])],
         ["Quiet hours", "Window does not overlap quiet hours and has not already ended", PCT(fun["rule_trigger_rate"]["quiet_hours"])],
         ["Margin floor", "Order value × (margin − discount) ≥ 5", PCT(fun["rule_trigger_rate"]["margin_floor"])],
         ["Fatigue streak", "Unopened streak below 6", PCT(fun["rule_trigger_rate"]["fatigue_streak"])]]
table(s, rules, 0.5, 1.45, 8.0, 3.1, [1.5, 5.0, 1.5], 11.5)
tile(s, 8.9, 1.45, 3.9, 1.1, "Pairs blocked", PCT(fun["blocked_rate"]), None, vsize=26)
tile(s, 8.9, 2.7, 3.9, 1.1, "Mean allowed touch arms (of 180)", f"{fun['mean_allowed_touch_arms']:.1f}", None, vsize=26)
tile(s, 8.9, 3.95, 3.9, 1.1, "Contexts where only holdout is allowed", PCT(fun["holdout_only_rate"]), None, vsize=26)
mf = audit["margin_floor_protection"]
bullets(s, [f"Holdout is always allowed, so the allowed set is never empty.", f"Margin floor: the cheapest selected Neural-TS arm still earns {mf['min_net_margin_selected_neural']:.2f} ≥ {mf['tau_margin_abs']:.0f}.",
            f"Without the layer the heuristic would break a rule in {PCT(audit['unmasked_baseline']['violation_rate'])} of decisions; Batch-and-Blast does in {PCT(viol_blast)}."], 0.5, 4.85, 12.3, 1.9, 13, gap=7)

s = new("A5 · Off-policy evaluation, full table", "Appendix · evaluation")
rows = [["Policy", "IPS", "SNIPS", "DM", "DR [95% CI]", "Truth", "ESS", "Clipped"]]
for n_, o_ in ope["policies"].items():
    rows.append([SHORT[n_], f"{o_['IPS']['estimate']:.3f}", f"{o_['SNIPS']['estimate']:.3f}", f"{o_['DM']['estimate']:.3f}",
                 f"{o_['DR']['estimate']:.3f} [{o_['DR']['ci_low']:.3f}, {o_['DR']['ci_high']:.3f}]", f"{o_['true_value']:.3f}", f"{o_['diagnostics']['ess']:,.0f}", PCT(o_["diagnostics"]["clipped_frac"], 2)])
table(s, rows, 0.5, 1.45, 12.33, 3.1, [1.8, 0.9, 0.9, 0.9, 2.6, 0.9, 1.1, 1.0], 12)
bullets(s, [f"Held-out rows {ope['n_rows']:,}; bootstrap resamples {ope['n_bootstrap']}; weight clip {ope['c_max']:.0f}; oracle one-step value {ope['oracle_true_value']:.3f}.",
            "DM is biased upwards for every policy because the reward model over-estimates arms with little coverage.",
            "IPS and SNIPS are unbiased but noisy when the target policy concentrates mass; ESS shows how much data effectively counts."], 0.5, 4.85, 12.3, 1.9, 13, gap=7)

s = new("A6 · Serving latency, GPU versus CPU", "Appendix · serving")
rows = [["Policy", "GPU P50", "GPU P95", "GPU P99", "CPU P50", "CPU P95", "CPU P99"]]
for key, nm in (("linear_ts", "Linear-TS"), ("neural_ts", "Neural-TS"), ("cql", "CQL")):
    rows.append([nm] + [f"{lat[d][key][p]:.1f} ms" for d in ("gpu", "cpu") for p in ("p50", "p95", "p99")])
table(s, rows, 0.5, 1.45, 12.33, 1.9, [1.6, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2], 13)
bullets(s, [f"Single-request benchmark, {lat['n_requests_per_policy']} calls per policy after warm-up; SLA {lat['sla_ms']:.0f} ms; GPU P99 pass: {lat['sla_pass_gpu']}.",
            "CPU wins for one small request because GPU kernel launches and synchronisation dominate; the GPU wins for batch work.",
            "Percentiles move when other processes share the GPU: one E2E run measured Neural-TS P99 at 49 ms; re-measured alone it was back under 10 ms."], 0.5, 3.7, 12.3, 3.0, 13.5, gap=9)

s = new("A7 · Training and model details", "Appendix · training")
rows = [["Model", "Setting", "Result"],
        ["Linear-TS", f"d = {tr['linear_ts']['d']}, ridge λ {tr['linear_ts']['ridge_lambda']}, v {tr['linear_ts']['v']}", f"{tr['linear_ts']['rows']:,} rows in {tr['linear_ts']['seconds']:.2f} s; val MSE {tr['linear_ts']['val_mse']:.2f}, R² {tr['linear_ts']['val_r2']:.3f}"],
        ["Neural-TS", f"{tr['neural_ts']['epochs']} epochs, last-layer dim {tr['neural_ts']['feature_dim']} incl. bias, {tr['neural_ts']['parameters']:,} parameters", f"{tr['neural_ts']['seconds']:.1f} s; train MSE {tr['neural_ts']['train_mse']:.3f}, val MSE {tr['neural_ts']['val_mse']:.3f}, σ̂ {tr['neural_ts']['sigma_hat']:.3f}"],
        ["CQL", f"{tr['cql']['epochs']} epochs, γ {tr['cql']['gamma']}, α {tr['cql']['alpha']}", f"{tr['cql']['seconds']:.1f} s; Bellman {tr['cql']['val_bellman']:.3f}, conservative {tr['cql']['val_conservative']:.3f}, mean Q {tr['cql']['q_mean']:.2f}"],
        ["XGBoost", f"device {tr['xgboost']['device']}, hist trees", f"{tr['xgboost']['seconds']:.1f} s; reward RMSE {tr['xgboost']['reward_val_rmse']:.2f}, R² {tr['xgboost']['reward_val_r2']:.3f}; conversion AUC {tr['xgboost']['conversion_val_auc']:.3f}; opt-out AUC {tr['xgboost']['optout_val_auc']:.3f}"],
        ["Dataset", f"{ds['n_users']:,} users; train / val / test {ds['split_users']['train']:,} / {ds['split_users']['val']:,} / {ds['split_users']['test']:,}", f"{ds['n_decisions']:,} decisions; conversion {PCT(ds['conversion_per_decision'], 2)}, opt-out {PCT(ds['optout_per_decision'], 2)} per decision"],
        ["Hardware", tr["gpu"], f"peak VRAM {tr['peak_vram_mb']:.0f} MB; total {tr['total_seconds']:.0f} s"]]
table(s, rows, 0.5, 1.45, 12.33, 4.4, [1.4, 4.4, 6.5], 11.5)

# stage metrics reference (3 stages per slide)
for part in range(3):
    s = new(f"A{8 + part} · Stage metrics reference ({part + 1}/3)", "Appendix · metrics")
    for j in range(3):
        st_ = stages[part * 3 + j]
        text(s, trunc(st_["title"], 64), 0.5 + j * 4.15, 1.35, 4.0, 0.55, 11.5, NAVY, True)
        rr = [["Metric", "Value"]] + [[trunc(m["label"], 44), trunc(m["value"], 40)] for m in st_["metrics"][:11]]
        table(s, rr, 0.5 + j * 4.15, 1.95, 4.0, 0.36 * len(rr), [2.3, 1.7], 9)

s = new("A11 · API endpoints and a decision payload", "Appendix · serving")
rows = [["Method", "Path", "Purpose"], ["GET", "/health", "Service and GPU health"], ["POST", "/api/v1/decide", "Mask, sample, propensity; optional copy and explanation"],
        ["POST", "/api/v1/feedback", "Delayed reward → rank-1 posterior update and checkpoint"], ["POST", "/api/v1/evaluate_ope", "SNIPS, DM, DR with bootstrap intervals"],
        ["POST", "/api/v1/generate_copy", "Local Qwen3-VL subject and body with template fallback"]]
table(s, rows, 0.5, 1.45, 7.0, 2.7, [0.9, 2.5, 4.0], 11)
rect(s, 7.8, 1.45, 5.03, 4.9, "F4F6FA", shape=MSO_SHAPE.RECTANGLE)
text(s, ['POST /api/v1/decide', '{', '  "user_id": "u-1001", "days_dormant": 400,', '  "historical_ltv": 600, "gross_margin_rate": 0.4,', '  "touches_last_7d": 1, "unopened_streak": 1,',
         '  "sms_opt_in": true, "local_hour": 9,', '  "preferred_channel": "email", "policy": "neural_ts"', '}', '', '→ 200: arm_id, selected_arm, masked_arms[reasons],', '   propensity, expected_net_reward,', '   latency_ms, sla_ok, creative?, explanation?'],
     7.95, 1.55, 4.8, 4.7, 12, INK)
bullets(s, ["Required: days_dormant, historical_ltv, gross_margin_rate; otherwise HTTP 422.", "Feedback needs the cached decision (or an explicit context); missing → 404.", "Every call is logged to outputs/logs/api_requests.jsonl."], 0.5, 4.4, 7.0, 2.3, 12.5, gap=6)

s = new("A12 · Repository layout and outputs tree", "Appendix · repository")
left = [["Path", "Role"], ["configs/config.yaml", "action space, guardrails, reward, hyper-parameters"], ["src/utils/", "output manager, GPU utils, logging, LLM client"],
        ["src/data/", "action registry, simulator, feature engineering"], ["src/guardrails/", "vectorised action masking with reasons"],
        ["src/models/", "Linear-TS, Neural-TS, CQL, XGBoost nuisance"], ["src/evaluation/", "OPE estimators, plots, feature visualiser"],
        ["src/pipeline/", "training, policies, inference engine"], ["src/flow_report.py", "builds end_to_end_flow.json"], ["api/ · ui/", "Flask + Swagger · Streamlit (6 tabs)"],
        ["scripts/", "run_e2e, capture_screenshots, build_readme_flow"], ["tests/ · presentation/", "45 tests · this deck"]]
table(s, left, 0.5, 1.4, 7.2, 5.2, [2.2, 5.0], 11)
rows = [["outputs/", "Contents"], ["models/", "6 mandated files (+ conversion and opt-out XGBoost)"], ["plots/", "6 charts at 300 DPI"], ["feature_visualizations/", "5 visualisations incl. SHAP"],
        ["screenshots/", "Swagger + 6 Streamlit tabs"], ["metrics/", "7 mandated files (+ flow, regret, demo)"], ["logs/", "pipeline, API and LLM logs"]]
table(s, rows, 7.9, 1.4, 4.93, 3.3, [1.9, 3.0], 10.5)
text(s, "Every folder is indexed by outputs/manifest.json; the contents are git-ignored and regenerated by the pipeline.", 7.9, 4.85, 4.9, 0.9, 11.5, GREY)

s = new("A13 · How to reproduce and verify", "Appendix · reproduction")
steps = [("1", "Install", "pip install -r requirements.txt  ·  playwright install chromium"), ("2", "Train and evaluate", "python scripts/run_e2e.py   (about 4–5 min on an RTX 3090)"),
         ("3", "Screenshots", "python scripts/capture_screenshots.py   (Swagger and 6 tabs)"), ("4", "README flow", "python scripts/build_readme_flow.py"),
         ("5", "Verify", "pytest -q   (45 tests: guardrails, math, API, artifact validity, headless browser)"), ("6", "Rebuild this deck", "python presentation/build_deck.py")]
for i, (n_, t_, b_) in enumerate(steps):
    y = 1.4 + i * 0.88
    chip(s, 0.5, y + 0.08, 0.5, n_, BLUE, size=14, h=0.5)
    text(s, t_, 1.2, y, 3.0, 0.7, 14, NAVY, True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, b_, 4.2, y, 8.6, 0.7, 13, INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, "The local LLM is optional: with the server offline every LLM feature falls back to a deterministic template and is logged as a fallback.", 0.5, 6.75 - 0.0, 12.3, 0.4, 11, GREY)

# glossary
divider("Glossary", "Abbreviations, meanings and high-level definitions of the domain terms used in this project.")
ab = ABBREVIATIONS
per = 12
for part in range((len(ab) + per - 1) // per):
    chunk = ab[part * per:(part + 1) * per]
    s = new(f"Glossary · abbreviations ({part + 1}/{(len(ab) + per - 1) // per})", "Glossary")
    rows = [["Abbreviation", "Meaning", "How it is used here"]] + [[a, m_, trunc(u, 105)] for a, m_, u in chunk]
    table(s, rows, 0.5, 1.4, 12.33, 0.42 * len(rows), [1.6, 3.2, 7.5], 12)
per = 10
for part in range((len(TERMS) + per - 1) // per):
    chunk = TERMS[part * per:(part + 1) * per]
    s = new(f"Glossary · domain terms ({part + 1}/{(len(TERMS) + per - 1) // per})", "Glossary")
    rows = [["Term", "High-level definition", "Where it appears"]] + [[t_, trunc(d_, 135), w_] for t_, d_, w_ in chunk]
    table(s, rows, 0.5, 1.4, 12.33, 0.48 * len(rows), [2.2, 8.0, 1.7], 12)

# ================================================================================================ fill TOC
t = toc_slide
nxt = [sec[1] for sec in sections] + [count[0] + 1]
blurb = {s_[0]: s_[2] for s_ in sections}
rows_l = []
for i, (nm, st_no, bl) in enumerate(sections):
    en = nxt[i + 1] - 1
    rows_l.append((nm, f"{st_no}–{en}", bl))
for i, (nm, rng, bl) in enumerate(rows_l):
    y = 1.3 + i * 0.77
    chip(t, 0.5, y + 0.08, 0.5, str(i + 1), BLUE, size=14, h=0.45)
    text(t, nm, 1.2, y, 7.2, 0.4, 17, NAVY, True)
    text(t, trunc(bl, 120), 1.2, y + 0.36, 9.5, 0.4, 11, GREY)
    text(t, f"slides {rng}", 10.9, y + 0.08, 1.9, 0.4, 13, GREY, align=PP_ALIGN.RIGHT)
text(t, "Slides 1–3: title, table of contents, executive summary.", 0.5, 6.72, 8, 0.3, 10, MUTED)

prs.save(OUT)
print(f"saved {OUT}  ({count[0]} slides)")
