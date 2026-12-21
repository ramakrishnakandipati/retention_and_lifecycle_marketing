"""Build the end-to-end presentation from the pipeline artifacts.  Usage: python presentation/build_deck.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deck_lib import *  # noqa: E402,F403
from src.utils.llm_client import template_message  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
M, SHOT = ROOT / "outputs/metrics", ROOT / "outputs/screenshots"
J = lambda n: json.loads((M / n).read_text())
fr, rep, mc, pol, aud = J("flow_report.json"), J("evaluation_report.json"), J("model_comparison.json"), J("policy_report.json"), J("leakage_audit.json")
scn = json.loads((SHOT / "scenarios.json").read_text())
cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
S, O, EX = fr["stages"], fr["overall"], fr["examples"]
s1, s2, s3, s4, s5, s6, s7, s8, s9 = (S[k] for k in sorted(S))
dl = pd.read_csv(M / "decile_lift.csv")
cb = pd.read_csv(M / "calibration_bins.csv")
cbu = pd.read_csv(M / "calibration_bins_uncalibrated.csv")
cs = pd.read_csv(M / "cohort_stability.csv")
pct = lambda x, d=1: f"{x * 100:.{d}f}%"
LBL = {"ecommerce_at_risk": "E-com at-risk", "ecommerce_habit_prone": "E-com habit-prone",
       "hospitality_at_risk": "Hotel at-risk", "hospitality_habit_prone": "Hotel habit-prone"}

HAB = [e for e in EX if e["kind"] == "habit_prone"]
RISK = [e for e in EX if e["kind"] == "at_risk"]
ph = sorted(e["s6_score"]["p_calibrated"] for e in HAB)
pr_ = sorted(e["s6_score"]["p_calibrated"] for e in RISK)
rep_hab = sum(e["s2_cutoff"]["target_y"] for e in HAB)
rep_risk = sum(e["s2_cutoff"]["target_y"] for e in RISK)
n_guard = sum(e["s8_policy"]["guardrail_applied"] for e in EX)
fi_r = sorted(e["s7_shap"]["friction_index"] for e in RISK)
fi_h = sorted(e["s7_shap"]["friction_index"] for e in HAB)
MMD = {r["model"]: r for r in mc["models"]}
PPD = {r["policy"]: r for r in mc["policies"]}
g_ = lambda v: f"{v:g}" if isinstance(v, (int, float)) else v
prs = new_prs()
N = {"n": 0}
SEC: dict[str, int] = {}


def slide(title, section="", subtitle=None, key=None):
    N["n"] += 1
    s = base_slide(prs, title, section, subtitle, N["n"])
    if key:
        SEC[key] = N["n"]
    return s


def ex_table(s, rows: dict, y, h=None, x=0.5, w=12.33, size=11):
    data = [["Worked example"] + [LBL[e["id"]] for e in EX]] + [[k] + [str(f(e)) for e in EX] for k, f in rows.items()]
    table(s, data, x, y, w, h or 0.34 * len(data), [2.2, 2.5, 2.5, 2.5, 2.5], size)


def stage_slide(num, key, title, what, formulas, tiles, ex_rows, sowhat, note, ex_y=None):
    ex_y = ex_y or (5.05 if len(formulas) >= 2 else 4.75)
    s = slide(f"Stage {num}: {title}", f"End-to-end flow · stage {num} of 9", key=key)
    bullets(s, what, 0.5, 1.25, 6.2, 2.4, 13)
    y = 3.55
    for fm in formulas:
        formula_img(s, fm, 0.6, y, 6.1, 17, 0.62)
        y += 0.7
    for i, (lab, val, sub) in enumerate(tiles[:4]):
        tile(s, 6.95 + (i % 2) * 2.98, 1.25 + (i // 2) * 1.12, 2.85, 1.02, lab, val, sub, BLUE if i % 2 == 0 else ORANGE, 22)
    rect(s, 6.95, 3.55, 5.83, 1.05, "FFF3E8")
    text(s, "So what", 7.05, 3.58, 2, 0.25, 10, ORANGE, True)
    text(s, sowhat, 7.05, 3.8, 5.65, 0.8, 11.5, INK)
    ex_table(s, ex_rows, ex_y)
    notes(s, note)
    return s


# =============================================================== 1 TITLE
N["n"] += 1
s = prs.slides.add_slide(prs.slide_layouts[6])
rect(s, 0, 0, W, H, NAVY)
rect(s, 0.6, 2.2, 0.1, 2.2, ORANGE)
text(s, "Onboarding-to-Habit Conversion", 0.9, 2.1, 11.5, 0.9, 44, WHITE, True)
text(s, "Second-order activation for E-Commerce and Hospitality", 0.9, 3.0, 11.5, 0.6, 24, "C9D6EE")
text(s, "GPU two-tower model (SASRec + XGBoost) · TreeSHAP friction drivers · margin-aware guardrail policy · local Qwen3-VL journeys",
     0.9, 3.7, 11.5, 0.8, 15, "9FB3D9")
text(s, "End-to-end flow, model comparison, metrics at every stage, scenarios, glossary", 0.9, 5.4, 11.5, 0.4, 14, "9FB3D9")
text(s, f"Built from the latest pipeline run on {O['gpu']} · synthetic data · {s1['customers']:,} customers", 0.9, 6.5, 11.5, 0.4, 11, "7C92BD")
notes(s, "Everything in this deck is generated from outputs/metrics/*.json by presentation/build_deck.py; rerun the pipeline and the deck to refresh.")

# =============================================================== 2 TOC (filled at end)
toc = slide("Table of contents", "Agenda")

# =============================================================== 3 EXEC SUMMARY
s = slide("Executive summary", "Overview", key="Executive summary")
text(s, "We predict which first-time customers will place a second order within 60 days, explain why, and choose a margin-safe action.", 0.5, 1.15, 12.3, 0.5, 16, GREY)
tl = [("ROC-AUC", f"{O['roc_auc']:.3f}", f"E {O['roc_auc_ecommerce']:.3f} · H {O['roc_auc_hospitality']:.3f}"),
      ("PR-AUC", f"{O['pr_auc']:.3f}", f"base rate {pct(O['base_rate'])}"),
      ("Calibration (ECE)", f"{O['ece']:.3f}", f"Brier {O['brier']:.3f}"),
      ("Top-decile lift", f"{O['top_decile_lift']:.2f}x", f"top 30% capture {pct(O['top3_capture'], 0)}"),
      ("Simulated repeat lift", f"{O['policy_repeat_lift_pct']:.1f}%", "assumed effect sizes"),
      ("Net contribution margin", f"${O['net_cm_policy']:,.0f}", f"{O['net_cm_vs_blanket']:+,.0f} vs blanket nudge")]
for i, t in enumerate(tl):
    tile(s, 0.5 + (i % 3) * 2.1, 1.85 + (i // 3) * 1.2, 2.0, 1.1, *t, accent=BLUE if i % 2 == 0 else ORANGE, vsize=20)
bullets(s, [("Flow:", "synthetic orders and clickstream, a hard T0+48h cutoff, two towers (tabular + SASRec sequence), calibrated GPU XGBoost, TreeSHAP, a Propensity x Friction router with a margin guardrail, and a Qwen3-VL message writer."),
            ("Finding 1:", f"logistic regression ({MMD['Logistic regression (tabular)']['roc_auc']:.3f}) matches the hybrid ({MMD['Hybrid two-tower + Platt']['roc_auc']:.3f}); the sequence tower adds no AUC on this synthetic data."),
            ("Finding 2:", "the margin guardrail is what protects value: highest net contribution margin of all policies tested, with lower repeat lift than a blanket nudge."),
            ("Caveat:", "policy lifts are simulated from assumed effect sizes. A holdout A/B is the next step.")], 6.9, 1.95, 5.9, 4.6, 13)
text(s, "All numbers: out-of-time test cohort, 15,000 customers, RTX 3090.", 0.5, 4.5, 6.2, 0.3, 11, GREY, italic=True)
rect(s, 0.5, 5.0, 6.2, 1.6, LIGHT)
text(s, "Why it matters", 0.65, 5.05, 3, 0.3, 11, BLUE, True)
text(s, "A second order inside 60 days is the strongest early sign of a lasting customer. Acting only where friction or low engagement is likely, and only where margin allows, avoids blanket discounts.", 0.65, 5.35, 5.9, 1.2, 13)

# =============================================================== 4 BUSINESS PROBLEM
s = slide("The business problem: second-order activation", "Overview", key="Business problem")
bullets(s, [("Goal:", "turn a first purchase (e-commerce order or hotel stay) into a repeat purchase within 60 days."),
            ("Why hard:", "after the first order we only see 48 hours of behaviour; early friction (late delivery, slow check-in) hides habit."),
            ("Why not discount everyone:", "blanket offers burn margin on customers who would return anyway."),
            ("Our answer:", "a calibrated propensity, an explanation of the drivers, a four-quadrant action router and a margin guardrail.")], 0.5, 1.3, 6.3, 3.4, 15)
table(s, [["", "E-Commerce", "Hospitality"],
          ["First event", "First order", "First stay / booking"],
          ["Friction signal", "Delivery delay vs promise (h)", "Check-in wait over SLA"],
          ["Habit signal", "Reorders, cart, wishlist, app", "Rebook views, amenities, loyalty"],
          ["Typical action", "Replenishment nudge, recovery credit", "Room upgrade, service recovery"],
          ["Repeat rate (synthetic)", pct(s1["repeat_rate_ecommerce"]), pct(s1["repeat_rate_hospitality"])]], 7.0, 1.3, 5.8, 2.6, [1.6, 2.2, 2.2], 12)
rect(s, 0.5, 4.9, 12.33, 1.7, LIGHT)
text(s, "Target definition", 0.65, 4.95, 3, 0.3, 11, BLUE, True)
formula_img(s, r"\mathcal{W}_{obs}=[T_0,\,T_0+48\mathrm{h}],\quad \mathcal{W}_{target}=(T_0+48\mathrm{h},\,T_0+60\mathrm{d}],\quad Y_i=\mathbb{I}\left(\exists\, o_{i,2}:\ t(o_{i,2})\in\mathcal{W}_{target}\right)", 0.7, 5.35, 11.8, 18, 0.6)
text(s, "Features come only from the observation window; the label only from the target window.", 0.65, 6.1, 11.5, 0.4, 12, GREY)

# =============================================================== 5 FLOW OVERVIEW
s = slide("End-to-end flow at a glance", "End-to-end flow", "Nine stages, each with a model or rule, a metric and a worked example", key="Flow overview")
st = [("1", "Data", "orders + clickstream\n+ friction", f"{s1['customers']:,} cust."),
      ("2", "Cutoff + target", "T0+48h guard\nY in (48h, 60d]", f"{pct(s2['obs_events'] / s2['raw_events'], 0)} events kept"),
      ("3", "Features", "tabular + friction", f"{s3['model_matrix_columns']} columns"),
      ("4", "Markov (GPU)", "path likelihood", f"AUC {s4['auc_1st_alone']:.2f}"),
      ("5", "SASRec (GPU)", "sequence tower", f"acc {pct(s5['next_action_acc_test'], 0)}"),
      ("6", "XGBoost + calib.", "propensity p", f"AUC {s6['roc_auc']:.3f}"),
      ("7", "TreeSHAP", "drivers + friction idx", f"err {s7['additivity_max_err']:.0e}"),
      ("8", "Policy", "router + guardrail", f"CM ${s8['net_cm_policy'] / 1000:.0f}k"),
      ("9", "Qwen3-VL", "message / journey", f"{s9['source_counts']['llm']}/4 live")]
bw, gap = 1.28, 0.1
for i, (n, a, b, m) in enumerate(st):
    x = 0.5 + i * (bw + gap)
    rect(s, x, 1.9, bw, 2.2, LIGHT, LINE)
    chip(s, x + 0.08, 1.98, 0.4, n, BLUE if i not in (3, 4) else ORANGE, h=0.3)
    text(s, a, x + 0.03, 2.35, bw - 0.06, 0.55, 12, NAVY, True)
    text(s, b.split("\n"), x + 0.03, 2.95, bw - 0.06, 0.7, 10, GREY)
    chip(s, x + 0.08, 3.68, bw - 0.16, m, NAVY, size=9)
    if i < 8:
        arrow(s, x + bw, 3.0, x + bw + gap, 3.0)
text(s, "Orange = the two sequence models. GPU: XGBoost (CUDA hist), SASRec (CUDA + bf16 autocast), Markov counts (CUDA tensors), TreeSHAP on GPU.", 0.5, 4.25, 12.3, 0.4, 12, GREY)
bullets(s, [("Towers:", "tower 1 = tabular + friction features; tower 2 = SASRec embedding of the 48h action sequence; Markov log-likelihood is appended as two scalar features."),
            ("Outputs per customer:", "calibrated 60-day repeat probability, top SHAP drivers, friction index, quadrant, action, expected net margin, and a message."),
            ("Serving:", "Flask API (5 endpoints, Swagger) and a Streamlit workbench share one inference layer.")], 0.5, 4.8, 12.3, 2.0, 14)

# =============================================================== 6 DOCUMENTATION MAP
s = slide("Documentation and system map (high level)", "End-to-end flow", "Where each stage lives in the repository, the docs and the interfaces", key="Documentation")
table(s, [["Stage", "Code", "Docs / artifact", "Interface"],
          ["1 Data", "src/data/synthetic_generator.py, schema.py", "ARCHITECTURE_AND_DATAFLOW.md", "-"],
          ["2 Cutoff + target", "src/features/temporal_splitter.py", "leakage rules; leakage_audit.json", "tests/test_leakage_and_features.py"],
          ["3 Features", "tabular_features.py, sequence_builder.py, assemble.py", "FEATURE_META groups", "Streamlit tab 2"],
          ["4 Markov", "src/models/markov_baseline.py", "MATHEMATICAL_FORMULATION.md s2", "Tab 3 ablation"],
          ["5 SASRec", "src/models/sequence_encoder.py", "formulation s3; sasrec.pt", "Tab 3 embeddings"],
          ["6 Scorer", "src/models/tabular_scorer.py", "formulation s4-5; evaluation_report.json", "POST /predict"],
          ["7 SHAP", "src/models/explainer.py", "formulation s6; shap_global.csv", "Tab 4 waterfall"],
          ["8 Policy", "src/policy/activation_engine.py, uplift_simulator.py", "GUARDRAIL_POLICY.md; policy_report.json", "Tab 5 simulator"],
          ["9 LLM", "src/utils/llm_client.py", "template fallback", "POST /generate-journey"],
          ["All", "run_end_to_end.py, src/inference.py", "README flow section; flow_report.json", "Tab 6, GET /metrics"]],
      0.5, 1.7, 12.33, 4.6, [1.3, 3.8, 3.6, 2.6], 11)
text(s, "Run order: python run_end_to_end.py  ->  pytest tests/ -v  ->  python api/app.py  /  streamlit run app/streamlit_app.py  ->  scripts/capture_screenshots.py", 0.5, 6.45, 12.3, 0.4, 12, GREY, italic=True)

# =============================================================== STAGES 7..15
stage_slide(1, "Stage 1: data", "customers, orders, clickstream",
            [("Input:", "first order attributes, SLA friction (promised vs actual), 7 days of post-purchase events, later orders."),
             ("Why synthetic:", "latent habit and friction drive both the first-48h behaviour and the later order, so the label is genuine."),
             ("Scale:", f"{s1['customers']:,} customers, {s1['orders']:,} orders, {s1['raw_events']:,} events.")],
            [r"\mathrm{logit}\,P(Y_i=1)=b_d+1.1\,h_i+0.35(B_i-2)-0.7\,f_i-0.8\,\delta_i+\epsilon_i"],
            [("Customers", f"{s1['customers']:,}", f"E {s1['ecommerce']:,} / H {s1['hospitality']:,}"), ("Orders", f"{s1['orders']:,}", None),
             ("Raw events (7d)", f"{s1['raw_events']:,}", None), ("Repeat rate E / H", f"{pct(s1['repeat_rate_ecommerce'])} / {pct(s1['repeat_rate_hospitality'])}", None)],
            {"First-order value": lambda e: f"{e['s1_data']['first_order']['value']:.0f}", "Delay vs promise (h)": lambda e: f"{e['s1_data']['friction']['delta_h']:+.2f}",
             "Issue reported": lambda e: e["s1_data"]["friction"]["issue_reported"]},
            "At-risk examples were picked for low propensity and high friction; habit-prone ones for high propensity and low friction.",
            "Synthetic data keeps ground truth known; real data needs the same windows and fields.")
stage_slide(2, "Stage 2: cutoff + target", "T0+48h cutoff and leakage-free target",
            [("Cutoff:", "events after T0+48h are dropped; app installs after 48h are hidden; only the first order feeds features."),
             ("Target:", "Y=1 only for an order in (T0+48h, T0+60d]; orders inside 48h or after day 60 do not count."),
             ("Split:", "out-of-time on T0: train < calibration < test.")],
            [r"\mathcal{W}_{obs}=[T_0,T_0+48\mathrm{h}],\ \ \mathcal{W}_{target}=(T_0+48\mathrm{h},T_0+60\mathrm{d}]"],
            [("Events kept", f"{s2['obs_events']:,}", f"of {s2['raw_events']:,}"), ("Dropped (post-cutoff)", f"{s2['events_dropped_post_cutoff']:,}", None),
             ("Max kept hour", f"{s2['max_obs_event_hour']:.1f}", "limit 48"), ("Installs hidden", f"{s2['installs_hidden_post_cutoff']:,}", f"target = truth {pct(s2['target_matches_generator_truth'], 0)}")],
            {"Events kept / dropped": lambda e: f"{e['s2_cutoff']['events_kept']} / {e['s2_cutoff']['events_dropped']}",
             "Later orders (day)": lambda e: e["s2_cutoff"]["actual_later_orders_days"] or "none", "Target Y": lambda e: e["s2_cutoff"]["target_y"]},
            "Over half of all events are discarded on purpose. Tests inject future events and confirm features do not change.",
            "Leakage is the most common silent failure in repeat-purchase models; the cutoff is enforced in training, tests and serving.")
stage_slide(3, "Stage 3: features", "tabular and friction features",
            [("Tabular:", "first-order value, items, category breadth, discount depth, margin, channel, 48h app adoption, browsing depth."),
             ("Friction:", "SLA delta, ratio and z-score, late flag, issue flag, support contacts, tracking lookups."),
             ("Tags:", "each feature is tagged friction / affinity / neutral for the SHAP friction index.")],
            [r"\mathbf{x}_i=[\mathbf{x}_i^{tab}\,\parallel\,\mathbf{x}_i^{friction}\,\parallel\,\mathbf{z}_i^{seq}]"],
            [("Model columns", f"{s3['model_matrix_columns']}", f"{s3['tabular_friction_features']} tab/friction + 32 z + 2 Markov"), ("Mean events in 48h", f"{s3['mean_events_48h']:.1f}", None),
             ("App installed <=48h", pct(s3["share_app_installed_48h"]), None), ("Late / issue", f"{pct(s3['share_late'], 0)} / {pct(s3['share_issue_reported'], 0)}", None)],
            {"Categories": lambda e: g_(e["s3_features"]["category_breadth"]), "Events in 48h": lambda e: g_(e["s3_features"]["n_events_48h"]),
             "App installed <=48h": lambda e: g_(e["s3_features"]["app_installed_48h"]), "Support contacts": lambda e: g_(e["s3_features"]["support_contacts_48h"])},
            f"Habit-prone examples logged {', '.join(g_(e['s3_features']['n_events_48h']) for e in HAB)} events in 48h; at-risk ones {', '.join(g_(e['s3_features']['n_events_48h']) for e in RISK)}.",
            "Same assemble() function is used in training and serving.", ex_y=4.7)
stage_slide(4, "Stage 4: Markov", "GPU Markov path likelihood (baseline)",
            [("Idea:", "how typical is this customer's action path under 1st- and 2nd-order transition matrices fitted on the train cohort?"),
             ("GPU:", "counts accumulated with index_put_ on CUDA tensors; Laplace smoothing; PAD excluded."),
             ("Use:", "baseline model and two extra features (LL 1st / 2nd).")],
            [r"\hat{P}_{uv}=\frac{N_{uv}+\alpha}{\sum_{w}(N_{uw}+\alpha)},\quad \mathcal{L}_{Markov}=\frac{1}{L-1}\sum_{t=1}^{L-1}\log \hat{P}_{S_t,S_{t+1}}"],
            [("Train mean LL (1st)", f"{s4['train_mean_ll_1st']:.3f}", None), ("Train mean LL (2nd)", f"{s4['train_mean_ll_2nd']:.3f}", None),
             ("ROC-AUC alone (1st)", f"{s4['auc_1st_alone']:.3f}", "below 0.5 = inverse"), ("ROC-AUC alone (2nd)", f"{s4['auc_2nd_alone']:.3f}", None)],
            {"LL 1st-order": lambda e: f"{e['s4_markov']['ll1']:.3f}", "LL 2nd-order": lambda e: f"{e['s4_markov']['ll2']:.3f}",
             "vs train mean": lambda e: f"{e['s4_markov']['ll1'] - e['s4_markov']['train_mean_ll1']:+.3f}"},
            "AUC below 0.5 means high-habit customers take less typical paths. As a ranking signal it is weak; as a feature it adds nothing measurable.",
            "A model that is consistently wrong in one direction still carries information, but here it is redundant with the counts.")
stage_slide(5, "Stage 5: SASRec", "CUDA causal Transformer sequence tower",
            [("Model:", f"2-layer causal Transformer, d=32, 4 heads, {s5['params']:,} parameters; bf16 autocast on GPU."),
             ("Training:", "label-free next-action prediction on the train cohort only, so it cannot leak the target."),
             ("Output:", "32-d masked-mean embedding z_seq per customer.")],
            [r"\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V,\quad M_{jk}=-\infty\cdot\mathbb{I}(k>j)",
             r"\mathcal{L}_{seq}=-\sum_{t=1}^{L-1}\log \hat{p}(s_{t+1}\mid s_{\leq t})"],
            [("Next-action CE", f"{s5['ce_first_epoch']:.2f} -> {s5['ce_last_epoch']:.2f}", f"{s5['epochs']} epochs"), ("Next-action accuracy", pct(s5["next_action_acc_test"]), "test, chance 1/19"),
             ("Embedding", "32-d", None), ("Parameters", f"{s5['params']:,}", None)],
            {"||z_seq||": lambda e: f"{e['s5_sasrec']['z_norm']:.2f}", "z_seq[0:4]": lambda e: e["s5_sasrec"]["z_head"][:4]},
            "The tower learns real structure (loss halves) but a GBDT on tabular counts already captures most of it on this data.",
            "Causal mask is unit-tested: changing future tokens does not change past hidden states.")
stage_slide(6, "Stage 6: GBDT scorer", "GPU XGBoost + probability calibration",
            [("Input:", "tabular + friction features, 32-d z_seq, 2 Markov scores."),
             ("Model:", f"XGBoost hist on CUDA, {s6['boosting_rounds']} rounds with early stopping on the latest 12% of train."),
             ("Calibration:", f"{s6['calibration']} scaling fitted on a separate calibration cohort.")],
            [r"f(\mathbf{x}_i)=\sum_{m=1}^{M}\eta\, h_m(\mathbf{x}_i),\qquad \hat{p}_i=\sigma(a\,f(\mathbf{x}_i)+b)",
             r"\mathrm{ECE}=\sum_{b=1}^{B}\frac{|B_b|}{N}\,\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|"],
            [("ROC-AUC", f"{s6['roc_auc']:.3f}", None), ("PR-AUC", f"{s6['pr_auc']:.3f}", f"base {pct(O['base_rate'])}"),
             ("ECE cal / raw", f"{s6['ece_calibrated']:.4f} / {s6['ece_raw']:.4f}", s6["calibration"]), ("Brier", f"{s6['brier']:.3f}", None)],
            {"Margin f(x)": lambda e: f"{e['s6_score']['margin']:+.2f}", "p raw": lambda e: pct(e["s6_score"]["p_raw"]),
             "p calibrated": lambda e: pct(e["s6_score"]["p_calibrated"]), "Actual": lambda e: "repeated" if e["s2_cutoff"]["target_y"] else "no repeat"},
            f"Habit-prone examples score {pct(ph[0], 0)}-{pct(ph[-1], 0)}, at-risk ones {pct(pr_[0], 0)}-{pct(pr_[-1], 0)}; {rep_hab} of 2 habit-prone and {rep_risk} of 2 at-risk actually repeated. Calibration does not beat raw GBDT here.",
            "Raw XGBoost log-loss output is already well calibrated on this data.")
stage_slide(7, "Stage 7: TreeSHAP", "drivers and the friction impact index",
            [("TreeSHAP:", "exact additive attributions in log-odds, computed on GPU."),
             ("Friction index:", "sum of the negative contributions of friction-tagged features."),
             ("Use:", "top positive/negative drivers feed the policy and the LLM prompt.")],
            [r"f(\mathbf{x}_i)=\phi_0+\sum_{j=1}^{D}\phi_{i,j},\qquad \Phi_i^{friction}=\sum_{j\in\mathcal{F}}\max(0,-\phi_{i,j})"],
            [("Additivity max error", f"{s7['additivity_max_err']:.0e}", "exactness check"), ("Friction index p50", f"{s7['friction_index_p50']:.3f}", None),
             ("Friction index p90", f"{s7['friction_index_p90']:.3f}", None), ("Top global driver", s7["top_features"][0]["label"].split(" (")[0], f"{s7['top_features'][0]['mean_abs_phi']:.2f} mean |phi|")],
            {"Friction index": lambda e: f"{e['s7_shap']['friction_index']:.3f}", "Affinity index": lambda e: f"{e['s7_shap']['affinity_index']:.3f}",
             "Top negative driver": lambda e: (e["s7_shap"]["negative"][0]["label"][:28] if e["s7_shap"]["negative"] else "-")},
            f"At-risk examples carry friction indices {fi_r[0]:.2f} and {fi_r[1]:.2f}; habit-prone ones {fi_h[0]:.2f} and {fi_h[1]:.2f}.",
            "SHAP values are in log-odds, so they add exactly to the model margin.")
stage_slide(8, "Stage 8: policy", "Propensity x Friction router with margin guardrail",
            [("Router:", "high/low propensity x high/low friction picks one of four actions."),
             ("Guardrail:", "if expected net margin of the planned action is not positive, fall back to a cheaper action, else do nothing."),
             ("Caveat:", "action lifts are assumed, not measured.")],
            [r"\mathbb{E}[\Delta CM_i(a)]=\left(\hat{p}_i(a)-\hat{p}_i(0)\right) m_i\,\mathrm{pLTV}_i-c_{inc}(a)-c_{chan}(a)"],
            [("Repeat lift", f"{s8['repeat_lift_pct']:.1f}%", f"blanket {s8['blanket_lift_pct']:.1f}%"), ("Net CM", f"${s8['net_cm_policy']:,.0f}", f"blanket ${s8['net_cm_blanket']:,.0f}"),
             ("Subsidy saved", f"${s8['subsidy_saved']:,.0f}", None), ("Guardrail fallbacks", pct(s8["guardrail_share"], 0), f"A/B n {s8['ab_n_per_arm']:,}/arm")],
            {"Quadrant": lambda e: e["s8_policy"]["quadrant"], "Matrix -> final action": lambda e: f"{e['s8_policy']['planned_action']} -> {e['s8_policy']['action']}",
             "E[dCM] $": lambda e: f"{e['s8_policy']['expected_dcm']:.2f}"},
            f"{n_guard} of 4 examples were downgraded by the guardrail: the planned action's expected net margin was not positive for them.",
            "Guardrail fallback is the main reason net margin beats blanket nudging.")
stage_slide(9, "Stage 9: LLM", "local Qwen3-VL message and journey",
            [("Model:", "qwen3-vl-30b-a3b-instruct served locally (OpenAI-compatible, LM Studio / vLLM / Ollama)."),
             ("Prompt:", "domain, action, top friction/affinity drivers; no scores shown to the customer."),
             ("Resilience:", "retries, circuit breaker and a deterministic template fallback; tests run offline.")],
            [],
            [("Live LLM messages", f"{s9['source_counts']['llm']}/4", None), ("Template fallbacks", f"{s9['source_counts']['template']}", None),
             ("Latency (example)", f"{EX[0]['s9_llm']['latency_ms']:.0f} ms", None), ("Diagnostic source", s9["diagnostic_source"], "executive summary")],
            {"Action": lambda e: e["s8_policy"]["action"], "Source": lambda e: e["s9_llm"]["source"], "Latency (ms)": lambda e: f"{e['s9_llm']['latency_ms']:.0f}"},
            "Copy is conditioned on the SHAP drivers. The message is advisory; the policy, not the LLM, decides who is contacted.",
            "Message quality is not scored automatically; a human review step is advised before sending.")

# =============================================================== MODEL CATALOGUE
s = slide("Model catalogue: every model in the flow", "Models & comparison", key="Model catalogue")
table(s, [["#", "Model", "Role in flow", "Framework / hardware", "Input -> output", "Key settings"],
          ["1", "Markov chain, 1st + 2nd order", "Sequence baseline + 2 features", "PyTorch tensors, CUDA", "token path -> mean log-likelihood", "alpha=0.5, 20 states"],
          ["2", "SASRec encoder", "Tower 2 (sequence)", "PyTorch, CUDA, bf16", "token path -> 32-d embedding", "2 layers, d=32, 4 heads, 8 epochs"],
          ["3", "Logistic regression", "Linear baseline", "scikit-learn, CPU", "tabular -> p", "standardised, median-imputed"],
          ["4", "XGBoost tabular-only", "Tower 1 alone", "XGBoost hist, CUDA", "tabular+friction -> p", f"depth 6, lr 0.05, early stop"],
          ["5", "XGBoost hybrid two-tower", "Production scorer", "XGBoost hist, CUDA", "tab + z_seq + Markov -> margin f(x)", f"{s6['boosting_rounds']} rounds"],
          ["6", "LightGBM hybrid", "CPU fallback", "LightGBM, CPU", "same features -> p", "same recipe"],
          ["7", "Platt / Isotonic calibrators", "Probability calibration", "scikit-learn", "margin -> calibrated p", "fit on calibration cohort"],
          ["8", "TreeSHAP", "Explainer", "XGBoost pred_contribs, CUDA", "x -> phi per feature", "log-odds space"],
          ["9", "Quadrant router + guardrail", "Decision policy", "NumPy rules", "p, friction, margin, pLTV -> action", f"p>={cfg['policy']['p_high']}, friction>={cfg['policy']['friction_high']}"],
          ["10", "Qwen3-VL-30B-A3B-Instruct", "Message / journey writer", "local server, OpenAI API", "action + drivers -> copy", "temp 0.4, template fallback"]],
      0.5, 1.3, 12.33, 5.3, [0.4, 2.5, 2.2, 2.5, 3.0, 2.6], 11)

# =============================================================== MODEL COMPARISON TABLE
s = slide("Model comparison across the flow: predictive models", "Models & comparison", "Same out-of-time test cohort for every row", key="Model comparison")
MM = mc["models"]
data = [["Model", "Stage", "ROC-AUC", "PR-AUC", "Top-decile lift", "Brier", "ECE"]]
for r in MM:
    data.append([r["model"], r["stage"], f"{r['roc_auc']:.3f}", f"{r['pr_auc']:.3f}", f"{r['top_decile_lift']:.2f}x",
                 "-" if r["brier"] is None else f"{r['brier']:.3f}", "-" if r["ece"] is None else f"{r['ece']:.4f}"])
hl = [i + 1 for i, r in enumerate(MM) if "production" in r["note"]]
table(s, data, 0.5, 1.7, 12.33, 4.3, [3.6, 1.2, 1.2, 1.2, 1.5, 1.1, 1.1], 11, hl_rows=hl)
text(s, "Highlighted = production configuration. Markov rows are rank scores (no probability); AUC below 0.5 = inverse relation.", 0.5, 6.1, 12.3, 0.3, 11, GREY, italic=True)
bullets(s, [f"Logistic regression, XGBoost and the hybrid are within {max(r['roc_auc'] for r in MM[3:]) - min(r['roc_auc'] for r in MM[3:] if r['model'] != 'XGBoost SASRec embedding only'):.3f} ROC-AUC: the synthetic signal is close to linear.",
            f"SASRec alone reaches {MMD['XGBoost SASRec embedding only']['roc_auc']:.3f} AUC: it carries real signal but nothing the tabular counts miss."], 0.5, 6.4, 12.3, 0.7, 12, gap=1)

# =============================================================== MODEL COMPARISON CHART
s = slide("Model comparison: ranking quality and what it means", "Models & comparison", key="Model comparison chart")
names = [r["model"].replace("Hybrid two-tower", "Hybrid") .replace("XGBoost ", "XGB ") for r in MM[1:]]
bar_chart(s, names, {"ROC-AUC": [r["roc_auc"] for r in MM[1:]], "PR-AUC": [r["pr_auc"] for r in MM[1:]]}, 0.4, 1.3, 8.3, 5.6, horizontal=True, vmin=0, vmax=0.9, size=10)
bullets(s, [("Best:", f"logistic regression {MMD['Logistic regression (tabular)']['roc_auc']:.3f} and tabular XGBoost {MMD['XGBoost tabular-only']['roc_auc']:.3f}."),
            ("Hybrid:", f"{MMD['Hybrid two-tower + Platt']['roc_auc']:.3f}, no gain; its value would come from richer real clickstreams."),
            ("Sequence only:", f"{MMD['XGBoost SASRec embedding only']['roc_auc']:.3f} shows the SASRec tower is informative."),
            ("Markov:", f"{MMD['Markov 1st-order LL']['roc_auc']:.2f}-{MMD['Markov 2nd-order LL']['roc_auc']:.2f} (inverse), the weakest signal."),
            ("Recommendation:", "ship the hybrid for the explanation stack, but start with the simplest model that meets the metric when data is real.")],
        8.9, 1.4, 4.0, 5.4, 13)

# =============================================================== CALIBRATION COMPARISON
s = slide("Model comparison: calibration (raw vs Platt vs isotonic)", "Models & comparison", key="Calibration comparison")
cal = {r["model"]: r for r in MM if r["model"].startswith("Hybrid")}
data = [["Hybrid output", "ROC-AUC", "PR-AUC", "Brier", "ECE"]] + [[k.replace("Hybrid two-tower, ", "").replace("Hybrid two-tower ", ""), f"{r['roc_auc']:.3f}", f"{r['pr_auc']:.3f}", f"{r['brier']:.4f}", f"{r['ece']:.4f}"] for k, r in cal.items()]
table(s, data, 0.5, 1.4, 5.8, 1.7, [2.2, 1, 1, 1, 1], 12)
bullets(s, ["Platt scaling changes ECE by +/-0.002 vs raw; isotonic lowers PR-AUC (ties from step function).",
            "The GBDT log-loss objective already yields calibrated scores; calibration matters more under cohort drift.",
            "Reliability bins below: 10 equal-mass bins on the test cohort."], 0.5, 3.3, 5.8, 3.0, 13)
line_xy(s, {"Perfect": [(0, 0), (0.8, 0.8)], "Raw GBDT": list(zip(cbu["conf"], cbu["acc"])), "Platt": list(zip(cb["conf"], cb["acc"]))},
        6.6, 1.3, 6.2, 5.5, title="Reliability diagram (test)", xmax=0.8, ymax=0.8)

# =============================================================== POLICY COMPARISON
s = slide("Model comparison: policies", "Models & comparison", "Expected repeat lift and net contribution margin on the same 15k test customers", key="Policy comparison")
PP = mc["policies"]
table(s, [["Policy", "Repeat lift", "Net CM ($)", "Subsidy saved ($)", "Note"]] + [[r["policy"], f"{r['repeat_lift_pct']:.1f}%", f"{r['net_cm']:,.0f}", f"{r['subsidy_saved']:,.0f}", r["note"]] for r in PP],
      0.5, 1.7, 7.4, 3.0, [3.0, 1.0, 1.1, 1.3, 2.2], 11, hl_rows=[len(PP)])
bar_chart(s, [r["policy"].replace("Propensity x Friction", "P x F") for r in PP], {"Net CM ($)": [r["net_cm"] for r in PP]}, 8.1, 1.4, 4.8, 3.8, horizontal=True, fmt="#,##0", legend=False, size=9)
bn, br, ng, gp = PPD["Blanket Replenishment_Nudge"], PPD["Blanket Service_Recovery"], PPD["Propensity x Friction, no guardrail"], PPD["Propensity x Friction + margin guardrail"]
bullets(s, [("Blanket nudge:", f"most practical lift ({bn['repeat_lift_pct']:.0f}%), but spends on everyone; ${gp['net_cm'] - bn['net_cm']:,.0f} less margin than the guardrail policy."),
            ("Blanket recovery:", f"{br['repeat_lift_pct']:.0f}% lift at the highest cost; net margin falls to ${br['net_cm']:,.0f}."),
            ("No guardrail:", f"router alone earns ${gp['net_cm'] - ng['net_cm']:,.0f} less than the guardrail version: it spends on customers who cannot repay it."),
            ("Takeaway:", "the guardrail trades lift for margin. Choose thresholds with the Tab 5 simulator and confirm lifts in a holdout.")], 0.5, 4.95, 12.3, 2.0, 13)

# =============================================================== LLM COMPARISON
s = slide("Model comparison: Qwen3-VL copy vs deterministic template", "Models & comparison", key="LLM comparison")
for i, e in enumerate(EX):
    x = 0.5 + i * 3.1
    rect(s, x, 1.3, 3.0, 3.75, LIGHT)
    text(s, LBL[e["id"]], x + 0.1, 1.33, 2.8, 0.3, 12, BLUE, True)
    text(s, "Qwen3-VL (live)", x + 0.1, 1.65, 2.8, 0.25, 10, GREY, True)
    text(s, e["s9_llm"]["text"], x + 0.1, 1.88, 2.8, 1.6, 10)
    text(s, "Template fallback", x + 0.1, 3.5, 2.8, 0.25, 10, GREY, True)
    text(s, template_message(e["domain"], e["s8_policy"]["action"], [d["label"] for d in e["s7_shap"]["negative"]], "Alex"), x + 0.1, 3.73, 2.8, 1.3, 10)
lat = sum(e["s9_llm"]["latency_ms"] for e in EX) / len(EX)
table(s, [["", "Qwen3-VL (live)", "Template fallback"],
          ["Tone and variety", "natural, varied wording", "fixed wording per action"],
          ["Uses SHAP drivers", "through the prompt; not always honoured", "names the top friction driver for recovery"],
          ["Latency", f"about {lat:.0f} ms per message", "under 1 ms"],
          ["Availability", "needs local server; circuit breaker after failures", "always available"],
          ["Risk", "may ignore friction or over-promise; human review advised", "generic but safe"]], 0.5, 5.2, 12.33, 1.75, [2, 5, 5], 10.5)

# =============================================================== OVERALL METRICS
s = slide("Overall metrics (flow level)", "Metrics", "Out-of-time test cohort, 15,000 customers", key="Overall metrics")
big = [("ROC-AUC", f"{O['roc_auc']:.3f}", f"E {O['roc_auc_ecommerce']:.3f} / H {O['roc_auc_hospitality']:.3f}"), ("PR-AUC", f"{O['pr_auc']:.3f}", f"base {pct(O['base_rate'])}"),
       ("Brier", f"{O['brier']:.3f}", "lower is better"), ("ECE", f"{O['ece']:.4f}", "10 equal-mass bins"),
       ("Top-decile lift", f"{O['top_decile_lift']:.2f}x", "vs base rate"), ("Top-30% capture", pct(O["top3_capture"], 0), "of all repeaters"),
       ("Simulated repeat lift", f"{O['policy_repeat_lift_pct']:.1f}%", "assumed effects"), ("Net CM", f"${O['net_cm_policy']:,.0f}", f"{O['net_cm_vs_blanket']:+,.0f} vs blanket"),
       ("Subsidy saved", f"${O['subsidy_saved']:,.0f}", "Suppress_Discount"), ("Pipeline runtime", f"{O['runtime_s']:.0f}s", O["gpu"]),
       ("SHAP additivity", f"{s7['additivity_max_err']:.0e}", "max abs error"), ("A/B size", f"{s8['ab_n_per_arm']:,}", "per arm, alpha .05, power .8")]
for i, t in enumerate(big):
    tile(s, 0.5 + (i % 4) * 3.1, 1.75 + (i // 4) * 1.6, 2.95, 1.4, *t, accent=BLUE if (i + i // 4) % 2 == 0 else ORANGE, vsize=28)

# =============================================================== FLOW-LEVEL FUNNEL
s = slide("Flow-level metrics: what survives each step", "Metrics", "Volume and signal as data moves through the flow", key="Flow-level metrics")
tot = s2["raw_events"]
bar_chart(s, ["Raw events (7d)", "Kept (<=48h)", "Dropped (>48h)"], {"Events (millions)": [tot / 1e6, s2["obs_events"] / 1e6, s2["events_dropped_post_cutoff"] / 1e6]}, 0.4, 1.5, 6.4, 4.2, colors=(BLUE,), fmt="0.00", legend=False, size=10, title="Events (millions)")
am = s8["action_share"]
bar_chart(s, [k.replace("_", " ") for k in am], {"% of test customers": [v * 100 for v in am.values()]}, 6.9, 1.5, 6.0, 4.2, colors=(ORANGE,), fmt="0.0", legend=False, size=10, title="Final action mix (%)")
bullets(s, [f"Events: {pct(s2['obs_events'] / tot, 0)} kept after the cutoff; {s2['installs_hidden_post_cutoff']:,} later app installs hidden.",
            f"Split: train {s2['split_sizes']['train']:,} / calibration {s2['split_sizes']['calib']:,} / test {s2['split_sizes']['test']:,}; {s2['split_sizes']['test']:,} customers scored; {pct(s8['guardrail_share'], 0)} had their planned action downgraded by the margin guardrail.",
            f"Signal: AUC moves {MMD['Base rate (no model)']['roc_auc']:.2f} (base rate) -> {MMD['XGBoost SASRec embedding only']['roc_auc']:.3f} (sequence only) -> {MMD['XGBoost tabular-only']['roc_auc']:.3f} (tabular) -> {MMD['Hybrid two-tower + Platt']['roc_auc']:.3f} (hybrid)."], 0.5, 5.8, 12.3, 1.2, 12.5, gap=2)

# =============================================================== STAGE SCORECARD
s = slide("Stage-level metrics scorecard", "Metrics", "One row per stage; reading guide in the last column", key="Stage scorecard")
table(s, [["Stage", "Key metrics", "Value", "Reading"],
          ["1 Data", "customers / repeat rate E, H", f"{s1['customers']:,} / {pct(s1['repeat_rate_ecommerce'], 0)}, {pct(s1['repeat_rate_hospitality'], 0)}", "balanced enough for PR-AUC"],
          ["2 Cutoff", "max kept event hour; target = truth", f"{s2['max_obs_event_hour']:.1f} h; {pct(s2['target_matches_generator_truth'], 0)}", "no leakage by construction"],
          ["3 Features", "model columns", f"{s3['model_matrix_columns']}", f"{s3['tabular_friction_features']} tab/friction + 32 + 2"],
          ["4 Markov", "ROC-AUC 1st / 2nd", f"{s4['auc_1st_alone']:.3f} / {s4['auc_2nd_alone']:.3f}", "inverse, weak"],
          ["5 SASRec", "next-action CE; accuracy", f"{s5['ce_first_epoch']:.2f}->{s5['ce_last_epoch']:.2f}; {pct(s5['next_action_acc_test'])}", "learns structure"],
          ["6 Scorer", "ROC-AUC; PR-AUC; ECE", f"{s6['roc_auc']:.3f}; {s6['pr_auc']:.3f}; {s6['ece_calibrated']:.4f}", "good ranking, calibrated"],
          ["7 SHAP", "additivity error; friction p90", f"{s7['additivity_max_err']:.0e}; {s7['friction_index_p90']:.3f}", "exact"],
          ["8 Policy", "repeat lift; net CM; fallbacks", f"{s8['repeat_lift_pct']:.1f}%; ${s8['net_cm_policy']:,.0f}; {pct(s8['guardrail_share'], 0)}", "simulated, needs A/B"],
          ["9 LLM", "live / template", f"{s9['source_counts']['llm']} / {s9['source_counts']['template']}", "fallback tested"]], 0.5, 1.7, 12.33, 4.8, [1.3, 3.4, 3.0, 2.8], 12)

# =============================================================== DECILE + DOMAIN
s = slide("Lift by decile and by domain", "Metrics", key="Lift and domain")
bar_chart(s, [f"D{int(d)}" for d in dl["decile"]], {"Lift vs base rate": list(dl["lift"])}, 0.4, 1.4, 6.6, 4.5, colors=(ORANGE,), fmt="0.00", legend=False, title="Decile lift (D1 = highest score)")
bd = rep["by_domain"]
table(s, [["Domain", "ROC-AUC", "PR-AUC", "Base rate", "ECE"]] + [[d.title(), f"{v['roc_auc']:.3f}", f"{v['pr_auc']:.3f}", pct(v["base_rate"]), f"{v['ece']:.3f}"] for d, v in bd.items()], 7.3, 1.5, 5.5, 1.3, [1.6, 1, 1, 1, 1], 12)
bullets(s, [f"D1 lifts repeat rate to {dl['repeat_rate'].iloc[0]:.0%} vs base {O['base_rate']:.0%}; D10 falls to {dl['repeat_rate'].iloc[-1]:.0%}.",
            "Both domains perform equally well (AUC 0.76), so one model serves both.",
            f"Cohort stability: monthly AUC ranges {cs['auc'].min():.3f} to {cs['auc'].max():.3f}; PSI max {cs['psi'].max():.3f} (below 0.1 = stable)."], 7.3, 3.0, 5.5, 3.5, 13)

# =============================================================== STORIES
def story(title, key, img, crop, persona, situation, see, decision, tag, num_label):
    s = slide(title, f"Scenario story {num_label}", key=key)
    pic = picture_fit(s, SHOT / img, 0.5, 1.3, 7.3, 5.0, crop)
    text(s, f"Streamlit {tag}, captured from the running app", 0.5, 1.3 + pic.height / 914400 + 0.05, 7.3, 0.3, 10, GREY, italic=True)
    rect(s, 8.05, 1.3, 4.78, 5.5, LIGHT)
    chip(s, 8.2, 1.4, 1.2, tag, ORANGE)
    text(s, "Who", 8.2, 1.85, 2, 0.25, 10, BLUE, True)
    text(s, persona, 8.2, 2.08, 4.5, 0.4, 13)
    text(s, "Situation", 8.2, 2.55, 2, 0.25, 10, BLUE, True)
    text(s, situation, 8.2, 2.78, 4.5, 1.0, 13)
    text(s, "What the screen shows", 8.2, 3.8, 3, 0.25, 10, BLUE, True)
    text(s, see, 8.2, 4.03, 4.5, 1.6, 13)
    text(s, "Decision", 8.2, 5.7, 2, 0.25, 10, BLUE, True)
    text(s, decision, 8.2, 5.93, 4.5, 0.85, 13, NAVY, True)
    return s


s = slide("Scenario stories: how the workbench is used", "Scenario stories", "Six short stories, each told with a real Streamlit screenshot", key="Stories intro")
table(s, [["#", "Story", "Persona", "Tab", "Question answered"],
          ["1", "Monday review", "Head of Lifecycle", "1 Overview", "Is the model healthy and what is the target?"],
          ["2", "Trust check", "Data analyst", "2 Data & Leakage", "Did anything from after 48h leak into features?"],
          ["3", "Model review", "ML engineer", "3 Diagnostics", "Is it calibrated and which drivers matter?"],
          ["4", "Late parcel", "CRM manager", "4 Simulator", "What do we do for a late-delivery e-commerce customer?"],
          ["5", "Slow check-in", "Hotel revenue manager", "4 Simulator", "And for a hotel guest who waited an hour?"],
          ["6", "Budget meeting", "Finance partner", "5 Policy & ROI", "How do thresholds change margin and subsidy?"],
          ["7", "Audit trail", "Product owner", "6 End-to-End Flow", "Show me four customers through every stage."]], 0.5, 1.8, 12.33, 4.2, [0.4, 2, 2.2, 2.2, 5], 13)
story("Story 1: Monday review", "Story 1", "01_overview_math.png", (0, 100, 1500, 1050), "Head of Lifecycle Marketing", "Opens the workbench before the weekly meeting to check model health and the lift target.",
      f"GPU status in the sidebar, ROC-AUC {O['roc_auc']:.3f}, PR-AUC {O['pr_auc']:.3f}, ECE {O['ece']:.3f}, the data-flow diagram and every formula.", "Model is healthy; lift numbers are simulated, so ask for a holdout test.", "Tab 1", "1")
story("Story 2: Trust check", "Story 2", "02_data_leakage.png", (300, 120, 1500, 1000), "Data analyst", "Worried that post-purchase behaviour after 48h could be inflating the score.",
      f"Event timing chart: grey bars after the 48h line are discarded. {s2['events_dropped_post_cutoff']:,} events dropped, max kept hour {s2['max_obs_event_hour']:.0f}.", "Leakage guard confirmed; sign off the feature set.", "Tab 2", "2")
story("Story 3: Model review", "Story 3", "03_model_diagnostics.png", (300, 120, 1500, 1100), "ML engineer", "Needs to confirm ranking, calibration and the sequence embedding before approving.",
      f"PR/ROC curves, reliability diagram (ECE {O['ece']:.3f}), decile lift {O['top_decile_lift']:.1f}x, tower ablation and global SHAP importance.", "Approve; note the sequence tower adds no AUC on this data.", "Tab 3", "3")
sc1, sc2 = scn["07_scenario_ecom_late_delivery"], scn["08_scenario_hotel_slow_checkin"]
story("Story 4: Late parcel (E-commerce)", "Story 4", "07_scenario_ecom_late_delivery.png", (0, 230, 1200, 1000), "CRM manager",
      f"First order of 60 delivered about {float(sc1['slider_value']):.0f} hours late, issue reported.",
      f"Propensity {sc1['propensity']}, friction index {sc1['friction_index']}; SHAP shows low engagement and delay as the drags. Router: {sc1['action'].replace('_', ' ')}.",
      ("Low-cost cadence only: a recovery credit would not pay back on a small basket." if sc1["action"] == "Low_Cost_Cadence" else f"Follow the router: {sc1['action'].replace('_', ' ')}."), "Tab 4", "4")
story("Story 5: Slow check-in (Hospitality)", "Story 5", "08_scenario_hotel_slow_checkin.png", (0, 230, 1200, 1000), "Hotel revenue manager",
      f"Guest on a 240 booking waited {float(sc2['slider_value']):.0f} minutes over SLA at check-in, issue reported.",
      f"Propensity {sc2['propensity']}, friction index {sc2['friction_index']}. Router: {sc2['action'].replace('_', ' ')}: the higher-value booking can repay the recovery offer.",
      ("Send service recovery (upgrade or credit) with a personal apology." if sc2["action"] == "Service_Recovery" else f"Follow the router: {sc2['action'].replace('_', ' ')}."), "Tab 4", "5")
story("Story 6: Budget meeting", "Story 6", "05_policy_roi.png", (300, 120, 1500, 1050), "Finance partner", "Asks how much margin and discount subsidy the policy protects, and how big a holdout test must be.",
      f"Thresholds and action costs as sliders; lift {s8['repeat_lift_pct']:.1f}%, net CM ${s8['net_cm_policy']:,.0f}, subsidy saved ${s8['subsidy_saved']:,.0f}; A/B calculator: {s8['ab_n_per_arm']:,} per arm.",
      "Keep thresholds; run a 90/10 holdout for 60 days to measure true lift.", "Tab 5", "6")
s = slide("Story 7: Audit trail, four customers through nine stages", "Scenario story 7", key="Story 7")
p1 = picture_fit(s, SHOT / "06_end_to_end_flow_1.png", 0.5, 1.3, 6.1, 5.2, (0, 100, 1200, 1350))
p2 = picture_fit(s, SHOT / "06_end_to_end_flow_3.png", 6.75, 1.3, 6.1, 5.2, (0, 780, 1200, 2030))
text(s, "Left: overall metrics, the four customers, stages 1-2. Right: stages 8-9 (policy and Qwen messages). Tab 6 holds all nine stages with metrics and example tables.", 0.5, 6.55, 12.3, 0.4, 11, GREY, italic=True)

# =============================================================== RISKS / NEXT STEPS
s = slide("Limits, assumptions and next steps", "Wrap-up", key="Limits")
bullets(s, [("Synthetic data:", "relationships are by design; AUC 0.76 is not a real-world expectation."),
            ("Assumed lifts:", "per-action effect sizes and costs are config placeholders; the +8-14% KPI is not demonstrated."),
            ("No sequence gain:", "SASRec adds nothing over tabular counts here; re-test on real clickstream."),
            ("Calibration:", "Platt/isotonic do not beat raw GBDT scores on this data."),
            ("LLM:", "copy can ignore the named friction; keep a human review and the template fallback."),
            ("Platform:", "torch.compile skipped (no Triton on native Windows); GPU XGBoost must run on a single worker thread.")], 0.5, 1.3, 6.2, 5.5, 14)
rect(s, 7.0, 1.3, 5.83, 5.5, LIGHT)
text(s, "Next steps", 7.15, 1.35, 3, 0.3, 14, ORANGE, True)
bullets(s, ["Run the pipeline on real orders and clickstream with the same cutoff.", "Estimate action lifts from a 90/10 holdout per quadrant.", "Compare against a simple logistic baseline first.",
            "Add monthly drift monitoring (PSI, ECE) from the cohort-stability output.", "Review LLM prompts with CRM and brand owners.", "Serve behind the Flask API with batch activation runs."], 7.15, 1.8, 5.5, 4.8, 14)

# =============================================================== APPENDIX
s = slide("Appendix", "Appendix", key="Appendix")
rect(s, 0, 0, W, H, NAVY)
text(s, "Appendix", 0.9, 2.6, 10, 1, 48, WHITE, True)
text(s, "A1 Repository  ·  A2-A3 Mathematics  ·  A4 Configuration  ·  A5 API  ·  A6 Leakage and tests  ·  A7 Policy assumptions  ·  A8 Cohort stability  ·  Glossary  ·  Abbreviations", 0.9, 3.8, 11.5, 1, 16, "9FB3D9")

s = slide("A1. Repository layout and artifacts", "Appendix", key="A1 Repository")
table(s, [["Path", "Content"],
          ["run_end_to_end.py", "orchestrator: data -> features -> GPU training -> calibration -> SHAP -> policy -> artifacts"],
          ["configs/config.yaml", "windows, split, model and policy settings"],
          ["src/data, features, models, policy, evaluation, utils", "generator, cutoff/features, Markov/SASRec/XGBoost/SHAP, router/simulator, metrics, GPU + LLM helpers"],
          ["src/inference.py", "shared serving layer (single GPU worker thread)"],
          ["api/app.py", "Flask + Flasgger: /health /predict /predict/batch /generate-journey /metrics"],
          ["app/streamlit_app.py, flow_tab.py", "6-tab workbench"],
          ["tests/", "26 tests: leakage, GPU models, policy, API, Playwright UI"],
          ["outputs/models, metrics, plots, logs, screenshots", "generated artifacts"],
          ["presentation/", "this deck, builder script and assets"]], 0.5, 1.4, 12.33, 5.2, [3.6, 8.5], 12)

s = slide("A2. Mathematical formulation (1/2)", "Appendix", key="A2 Math")
fx = [("Windows and target", r"\mathcal{W}_{obs}=[T_0,T_0+\Delta t],\ \Delta t=48\mathrm{h};\quad \mathcal{W}_{target}=(T_0+\Delta t,T_0+60\mathrm{d}];\quad Y_i=\mathbb{I}\left(\exists\, o_{i,2}:\ t(o_{i,2})\in\mathcal{W}_{target}\right)"),
      ("Markov baseline", r"\hat{P}_{uv}=\frac{N_{uv}+\alpha}{\sum_{w\in\mathcal{V}}(N_{uw}+\alpha)},\qquad \mathcal{L}_{Markov}(S_{1:L})=\frac{1}{L-1}\sum_{t=1}^{L-1}\log \hat{P}_{S_t,S_{t+1}}"),
      ("SASRec attention", r"\mathbf{E}_t=\mathbf{e}_{s_t}+\mathbf{p}_t,\quad \mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V,\quad M_{jk}=-\infty\cdot\mathbb{I}(k>j)"),
      ("SASRec objective", r"\mathcal{L}_{seq}=-\sum_{t=1}^{L-1}\log \hat{p}(s_{t+1}\mid s_{\leq t}),\qquad \mathbf{z}_i^{seq}\in\mathbb{R}^{32}")]
y = 1.35
for lab, f_ in fx:
    text(s, lab, 0.5, y, 3, 0.3, 12, BLUE, True)
    formula_img(s, f_, 0.7, y + 0.32, 12.0, 17, 0.75)
    y += 1.35
s = slide("A3. Mathematical formulation (2/2)", "Appendix", key="A3 Math")
fx = [("Hybrid scoring and calibration", r"\mathbf{x}_i=[\mathbf{x}_i^{tab}\parallel\mathbf{x}_i^{friction}\parallel\mathbf{z}_i^{seq}],\quad f(\mathbf{x}_i)=\sum_{m=1}^{M}\eta\, h_m(\mathbf{x}_i),\quad \hat{p}_i=\sigma(a f(\mathbf{x}_i)+b)"),
      ("Expected calibration error", r"\mathrm{ECE}=\sum_{b=1}^{B}\frac{|B_b|}{N}\left|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\right|"),
      ("TreeSHAP and friction index", r"f(\mathbf{x}_i)=\phi_0+\sum_{j=1}^{D}\phi_{i,j},\qquad \Phi_i^{friction}=\sum_{j\in\mathcal{F}_{friction}}\max(0,-\phi_{i,j})"),
      ("Expected net contribution", r"\mathbb{E}[\Delta CM_i(a)]=\left(\hat{p}_i(a)-\hat{p}_i(0)\right) m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)+s(a)"),
      ("A/B sample size per arm", r"n=\frac{2\left(z_{1-\alpha/2}+z_{1-\beta}\right)^2\,\bar{p}(1-\bar{p})}{(p_1-p_0)^2}")]
y = 1.3
for lab, f_ in fx:
    text(s, lab, 0.5, y, 4, 0.3, 12, BLUE, True)
    formula_img(s, f_, 0.7, y + 0.3, 12.0, 17, 0.7)
    y += 1.1

s = slide("A4. Configuration and hyperparameters", "Appendix", key="A4 Config")
sq, tb, po = cfg["sequence_encoder"], cfg["tabular"]["xgb"], cfg["policy"]
table(s, [["Group", "Setting", "Value"],
          ["Windows", "observation / target", f"{cfg['windows']['obs_hours']} h / {cfg['windows']['target_days']} d"],
          ["Data", "customers; domain mix; max sequence length", f"{cfg['data']['n_customers']:,}; {cfg['data']['domain_mix']}; {cfg['data']['max_seq_len']}"],
          ["Split", "train / calibration / test", f"{cfg['split']['train_frac']:.0%} / {cfg['split']['calib_frac']:.0%} / {1 - cfg['split']['train_frac'] - cfg['split']['calib_frac']:.0%} (out-of-time)"],
          ["Markov", "Laplace alpha", cfg["markov"]["alpha"]],
          ["SASRec", "d_model, heads, layers, dropout, epochs, lr", f"{sq['d_model']}, {sq['n_heads']}, {sq['n_layers']}, {sq['dropout']}, {sq['epochs']}, {sq['lr']}"],
          ["XGBoost", "trees, lr, depth, subsample, colsample", f"{tb['n_estimators']} (early stop {tb['early_stopping_rounds']}), {tb['learning_rate']}, {tb['max_depth']}, {tb['subsample']}, {tb['colsample_bytree']}"],
          ["Calibration", "method", cfg["tabular"]["calibration"]],
          ["Policy", "p_high, friction_high, min margin", f"{po['p_high']}, {po['friction_high']}, {po['min_margin']}"],
          ["A/B", "alpha, power", f"{po['ab']['alpha']}, {po['ab']['power']}"]], 0.5, 1.4, 12.33, 5.0, [1.6, 4.2, 5], 12)

s = slide("A5. API contracts", "Appendix", "Flask + Flasgger; Swagger UI at /apidocs", key="A5 API")
table(s, [["Endpoint", "Request", "Response"],
          ["GET /api/v1/health", "-", "status, GPU (name, VRAM, cc), model manifest, LLM connectivity"],
          ["POST /api/v1/predict", "domain, first-order attrs, friction, events[], with_message", "propensity_60d, markov_ll, friction_index, drivers, cohort, action, expected_net_cm, message"],
          ["POST /api/v1/predict/batch", "customers[] (<= 20,000)", "per-customer results + summary (action/cohort counts, deciles, total CM)"],
          ["POST /api/v1/generate-journey", "domain, positive_drivers[], negative_drivers[]", "journey text, source llm|template, steps[]"],
          ["GET /api/v1/metrics", "-", "evaluation, policy, leakage audit, calibration bins, decile lift, ROI grid"]], 0.5, 1.8, 12.33, 3.2, [2.6, 4, 5.5], 12)
bullets(s, ["Errors: JSON {error:{code,message,details}, request_id}; 422 validation, 400 bad JSON / unknown action, 404, 500.", "Every response carries X-Latency-ms and X-Request-Id."], 0.5, 5.3, 12.3, 1.2, 13)

s = slide("A6. Leakage rules and test suite", "Appendix", key="A6 Tests")
bullets(s, [("Rule 1:", "features derive only from events with hours_since_t0 <= 48; installs after 48h are hidden."),
            ("Rule 2:", "label from later orders in (48h, 60d] only; early and late orders excluded."),
            ("Rule 3:", "split by T0: train < calibration < test; encoder and Markov fitted on train only; calibrator on a disjoint cohort."),
            ("Rule 4:", "serving applies the same cutoff to request events.")], 0.5, 1.3, 6.2, 4.5, 14)
table(s, [["Test file", "Covers"], ["test_leakage_and_features", "cutoff, invariance to future events, target window, split order, padding, serving guard"],
          ["test_gpu_models_and_policy", "CUDA placement, Markov normalisation, SASRec causality, XGBoost on cuda, routing, guardrail, simulator"],
          ["test_flask_api", "all 5 endpoints, validation errors, template fallback, Swagger spec"],
          ["test_streamlit_e2e", "Playwright: all 6 tabs render, formulas, waterfall, calculator, flow tab"]], 7.0, 1.3, 5.8, 3.6, [2, 3.6], 11)
text(s, "Latest run: 26 passed.", 7.0, 5.1, 5, 0.4, 14, GREEN, True)

s = slide("A7. Policy assumptions (config, not measured)", "Appendix", key="A7 Policy")
table(s, [["Action", "Relative lift", "Incentive $", "Channel $", "Subsidy saved $"]] + [[a, f"{v['rel_lift']:+.0%}", v["incentive_cost"], v["channel_cost"], v["subsidy_saved"]] for a, v in po["actions"].items()], 0.5, 1.4, 8.0, 2.4, [3, 1.5, 1.5, 1.5, 1.8], 13)
table(s, [["Quadrant", "Planned action"]] + [[k.replace("_", " "), v] for k, v in po["matrix"].items()], 8.8, 1.4, 4.0, 2.4, [2, 2.4], 12)
bullets(s, ["Guardrail: if E[dCM] of the planned action <= min margin, use Low_Cost_Cadence; if that also fails, No_Action.",
            "pLTV is revenue lifetime value; contribution = margin % x pLTV.",
            "Replace these placeholders with holdout estimates before using the dollar figures."], 0.5, 4.2, 12.3, 2.0, 14)

s = slide("A8. Cohort stability (test months)", "Appendix", key="A8 Stability")
table(s, [["Month", "n", "Base rate", "AUC", "ECE", "PSI vs train"]] + [[r["month"], int(r["n"]), f"{r['base_rate']:.3f}", f"{r['auc']:.3f}", f"{r['ece']:.3f}", f"{r['psi']:.3f}"] for _, r in cs.iterrows()],
      0.5, 1.4, 8.4, min(5.2, 0.4 * (len(cs) + 1)), [1.4, 1, 1.2, 1, 1, 1.4], 12)
bullets(s, ["Out-of-time months are scored with a frozen model; AUC and calibration stay stable.", "PSI below 0.1 indicates no meaningful shift in the score distribution."], 9.2, 1.4, 3.6, 3, 13)

# =============================================================== GLOSSARY
GL = [
    ("Second-order activation", "-", "Getting a first-time customer to place a second order; the key early indicator of a lasting customer."),
    ("Onboarding window", "W_obs", "The first 48 hours after the first order; the only period whose behaviour the model may use."),
    ("Target window", "W_target", "Days 2 to 60 after the first order, where a repeat order counts as success."),
    ("T0", "-", "Timestamp of the customer's first order or check-in."),
    ("Habit (latent)", "h", "Underlying tendency to come back; unobserved, inferred from behaviour. Known only in synthetic data."),
    ("Friction", "f / Phi", "Anything that makes the first experience worse: late delivery, slow check-in, support contacts, issues."),
    ("Affinity", "-", "Signals of interest: cart, wishlist, reorder view, loyalty, rebook views, amenities."),
    ("Propensity", "p-hat", "Calibrated probability of a second order within 60 days."),
    ("Cohort", "-", "Customers whose first order falls in the same period; used for out-of-time splits."),
    ("Holdout / A/B test", "-", "A randomly withheld group receiving no program, used to measure true lift."),
    ("Replenishment nudge", "-", "Reminder or small incentive to reorder consumables or rebook a stay."),
    ("Service recovery", "-", "Apology plus credit or upgrade after a bad first experience."),
    ("Discount suppression", "-", "Withholding a discount from customers likely to return anyway, saving subsidy."),
    ("Low-cost cadence", "-", "Cheap lifecycle messaging (email/push) used when costly actions do not pay back."),
    ("Margin guardrail", "gamma", "Rule that blocks any action whose expected net contribution is not positive."),
    ("Contribution margin", "CM", "Revenue minus variable costs; here margin % x pLTV minus incentive and channel cost."),
    ("Predicted lifetime value", "pLTV", "Expected future revenue from a customer, known at T0."),
    ("SLA", "SLA", "Service-level agreement: promised delivery time or check-in wait."),
    ("Basket / category breadth", "B", "Number of distinct categories or services in the first order."),
    ("Subsidy", "s(a)", "Discount spend avoided or incurred by an action."),
]
GL2 = [
    ("Data leakage", "-", "Using information from after the prediction time, which inflates metrics and fails in production."),
    ("Out-of-time split", "-", "Train on earlier cohorts, calibrate and test on later ones, as in deployment."),
    ("Markov chain", "-", "Model where the next action depends only on the current (1st order) or last two (2nd order) actions."),
    ("Laplace smoothing", "alpha", "Adds a small count to every transition so unseen paths do not get zero probability."),
    ("Log-likelihood", "LL", "Average log probability of a path under the Markov model; higher means more typical."),
    ("Transformer / SASRec", "SASRec", "Self-attentive sequential recommender; a causal Transformer that reads actions in order."),
    ("Causal mask", "M", "Prevents a position from attending to later positions."),
    ("Embedding", "z", "A dense vector summarising a customer's action sequence (here 32 numbers)."),
    ("GBDT / XGBoost / LightGBM", "GBDT", "Ensembles of boosted decision trees; XGBoost runs on the GPU here, LightGBM is the CPU fallback."),
    ("Calibration", "-", "Making predicted probabilities match observed frequencies."),
    ("Platt scaling / isotonic", "-", "Two ways to calibrate: a fitted sigmoid on the margin, or a monotone step function."),
    ("Expected calibration error", "ECE", "Weighted average gap between predicted and observed rates across probability bins."),
    ("Brier score", "-", "Mean squared error of predicted probabilities; lower is better."),
    ("ROC-AUC", "AUC", "Probability a random repeater is scored above a random non-repeater; 0.5 = chance."),
    ("PR-AUC", "AP", "Area under the precision-recall curve; informative when repeaters are a minority."),
    ("Decile lift", "-", "Repeat rate in a score decile divided by the overall repeat rate."),
    ("Population stability index", "PSI", "Measure of drift between two score distributions; below 0.1 is stable."),
    ("SHAP / TreeSHAP", "phi", "Additive per-feature contribution to a prediction; exact for tree models."),
    ("Friction Impact Index", "Phi", "Sum of the negative SHAP contributions of friction features for one customer."),
    ("Margin (log-odds)", "f(x)", "Raw model score before the sigmoid; SHAP values add up to it."),
]
GL3 = [
    ("CUDA", "-", "NVIDIA GPU computing platform used for training and inference."),
    ("bf16 autocast", "bf16", "Mixed precision using bfloat16 arithmetic for speed; weights stay in fp32."),
    ("VRAM", "-", "Memory on the GPU."),
    ("UMAP / PCA", "-", "Methods that project embeddings to 2-D for plotting."),
    ("LLM", "LLM", "Large language model; here Qwen3-VL-30B-A3B-Instruct running locally."),
    ("OpenAI-compatible endpoint", "-", "Local server (LM Studio, vLLM, Ollama) exposing the /v1/chat/completions API."),
    ("Template fallback", "-", "Deterministic text used when the LLM server is unavailable."),
    ("Swagger / Flasgger", "-", "Interactive API documentation served at /apidocs."),
    ("Minimum detectable effect", "MDE", "Smallest relative lift the A/B test is sized to detect."),
    ("Key performance indicator", "KPI", "Headline business measure, here 60-day repeat conversion."),
    ("Playwright", "-", "Headless-browser tool used to test the Streamlit app and take screenshots."),
    ("Synthetic data", "-", "Generated customers with known ground truth; results are illustrative, not real performance."),
    ("E-Commerce / Hospitality", "E / H", "The two domains: online retail orders and hotel stays."),
    ("Worked example", "-", "One of four fixed test customers traced through every stage."),
    ("Blanket policy", "-", "Giving every customer the same action, used as a comparison."),
]
for i, (nm, rows) in enumerate((("Glossary (1/3): business and domain terms", GL), ("Glossary (2/3): modelling terms", GL2), ("Glossary (3/3): platform and delivery terms", GL3))):
    s = slide(nm, "Glossary", key=f"Glossary {i + 1}")
    half = (len(rows) + 1) // 2
    for k, chunk in enumerate((rows[:half], rows[half:])):
        table(s, [["Term", "Abbr.", "Meaning"]] + [list(r) for r in chunk], 0.4 + k * 6.3, 1.3, 6.15, 5.6, [1.7, 0.7, 3.6], 9.5, first_col_bold=True)

AB = [("A/B", "Controlled experiment with a holdout"), ("AP / PR-AUC", "Average precision / area under precision-recall curve"), ("API", "Application programming interface"),
      ("AUC / ROC-AUC", "Area under the ROC curve"), ("bf16", "bfloat16 numeric format"), ("CE", "Cross-entropy"), ("CM", "Contribution margin"), ("CUDA", "NVIDIA GPU compute platform"),
      ("E / H", "E-Commerce / Hospitality"), ("ECE", "Expected calibration error"), ("GBDT", "Gradient-boosted decision trees"), ("KPI", "Key performance indicator"),
      ("LL", "Log-likelihood"), ("LLM", "Large language model"), ("MDE", "Minimum detectable effect"), ("PCA", "Principal component analysis"), ("pLTV", "Predicted lifetime value"),
      ("PSI", "Population stability index"), ("SASRec", "Self-attentive sequential recommendation model"), ("SHAP", "Shapley additive explanations"), ("SLA", "Service-level agreement"),
      ("UMAP", "Uniform manifold approximation and projection"), ("VRAM", "GPU video memory"), ("T0", "Time of first order"), ("W_obs / W_target", "Observation / target window")]
s = slide("Abbreviations", "Glossary", key="Abbreviations")
for k in range(3):
    ch = AB[k * 9:(k + 1) * 9]
    table(s, [["Abbr.", "Meaning"]] + [list(r) for r in ch], 0.4 + k * 4.2, 1.3, 4.1, 5.2, [1.2, 2.9], 11)

# =============================================================== TOC fill
groups = [("Overview", ["Executive summary", "Business problem"]), ("End-to-end flow", ["Flow overview", "Documentation"] + [f"Stage {i}: {n}" for i, n in
          [(1, "data"), (2, "cutoff + target"), (3, "features"), (4, "Markov"), (5, "SASRec"), (6, "GBDT scorer"), (7, "TreeSHAP"), (8, "policy"), (9, "LLM")]]),
          ("Models and comparison", ["Model catalogue", "Model comparison", "Model comparison chart", "Calibration comparison", "Policy comparison", "LLM comparison"]),
          ("Metrics", ["Overall metrics", "Flow-level metrics", "Stage scorecard", "Lift and domain"]),
          ("Scenario stories", ["Stories intro", "Story 1", "Story 2", "Story 3", "Story 4", "Story 5", "Story 6", "Story 7"]),
          ("Wrap-up", ["Limits"]), ("Appendix", ["Appendix", "A1 Repository", "A2 Math", "A3 Math", "A4 Config", "A5 API", "A6 Tests", "A7 Policy", "A8 Stability", "Glossary 1", "Glossary 3", "Abbreviations"])]
rows = [(g, SEC[items[0]], SEC[items[-1]]) for g, items in groups]
table(toc, [["Section", "Slides", "Contents"]] + [[g, f"{a}" if a == b else f"{a}-{b}", c] for (g, a, b), c in zip(rows, [
    "Executive summary, business problem", "Flow at a glance, documentation map, stages 1-9 with metrics and four worked customers",
    "Catalogue of 10 models; predictive, calibration, policy and LLM comparisons", "Overall, flow-level and stage-level metrics, lift by decile and domain",
    "Seven stories told with Streamlit screenshots", "Limits, assumptions and next steps",
    "Repository, math, config, API, tests, policy assumptions, stability, glossary (3), abbreviations"])], 0.5, 1.5, 12.33, 4.6, [2.6, 1.0, 8.7], 14)
text(toc, "Glossary and abbreviations start at slide %d." % SEC["Glossary 1"], 0.5, 6.3, 12, 0.4, 12, GREY, italic=True)

out = HERE / "Onboarding_to_Habit_End_to_End.pptx"
prs.save(out)
print("saved", out, "slides:", N["n"])
