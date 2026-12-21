"""Rewrite the README block between <!-- FLOW:START --> and <!-- FLOW:END --> from outputs/metrics/flow_report.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fr = json.loads((ROOT / "outputs/metrics/flow_report.json").read_text())
S, O, EX = fr["stages"], fr["overall"], fr["examples"]
pct = lambda x, d=1: f"{x * 100:.{d}f}%"
L = {"ecommerce_at_risk": "E-com at-risk", "ecommerce_habit_prone": "E-com habit-prone",
     "hospitality_at_risk": "Hotel at-risk", "hospitality_habit_prone": "Hotel habit-prone"}


def table(rows):
    h = "| |" + "|".join(L[e["id"]] for e in EX) + "|\n|---|" + "---|" * len(EX) + "\n"
    return h + "".join(f"| {k} |" + "|".join(str(f(e)) for e in EX) + "|\n" for k, f in rows.items())


s1, s2, s3, s4, s5, s6, s7, s8, s9 = (S[k] for k in sorted(S))
o = []
o.append(f"""### Overall metrics (out-of-time test cohort, {s2['split_sizes']['test']:,} customers)
| ROC-AUC (E / H) | PR-AUC (base {pct(O['base_rate'])}) | Brier | ECE | Top-decile lift | Top-30% capture | Simulated repeat lift | Net CM | vs blanket | Subsidy saved |
|---|---|---|---|---|---|---|---|---|---|
| {O['roc_auc']:.3f} ({O['roc_auc_ecommerce']:.3f} / {O['roc_auc_hospitality']:.3f}) | {O['pr_auc']:.3f} | {O['brier']:.3f} | {O['ece']:.3f} | {O['top_decile_lift']:.2f}x | {pct(O['top3_capture'], 0)} | {O['policy_repeat_lift_pct']:.1f}% (assumed effects) | ${O['net_cm_policy']:,.0f} | {O['net_cm_vs_blanket']:+,.0f} | ${O['subsidy_saved']:,.0f} |

Pipeline runtime {O['runtime_s']:.0f}s on {O['gpu']}.

### Four worked customers (same four are traced through every stage)
""")
o.append(table({"Customer id": lambda e: e["customer_id"], "Calibrated 60d propensity": lambda e: pct(e["s6_score"]["p_calibrated"]),
                "Action": lambda e: e["s8_policy"]["action"], "Actual outcome": lambda e: "repeated" if e["s2_cutoff"]["target_y"] else "no repeat"}))
o.append(f"""
### Stage 1: data
{s1['customers']:,} customers (E {s1['ecommerce']:,} / H {s1['hospitality']:,}), {s1['orders']:,} orders, {s1['raw_events']:,} raw events; repeat rate E {pct(s1['repeat_rate_ecommerce'])} / H {pct(s1['repeat_rate_hospitality'])}.

""")
o.append(table({"First-order value": lambda e: f"{e['s1_data']['first_order']['value']:.0f}",
                "Categories": lambda e: e["s1_data"]["first_order"]["categories"], "Discount": lambda e: pct(e["s1_data"]["first_order"]["discount"], 0),
                "Delay vs promise (h)": lambda e: f"{e['s1_data']['friction']['delta_h']:+.2f}", "Issue reported": lambda e: e["s1_data"]["friction"]["issue_reported"],
                "Raw events (7d)": lambda e: e["s1_data"]["raw_events_7d"]}))
o.append(f"""
### Stage 2: T0+48h cutoff and target
{s2['obs_events']:,} of {s2['raw_events']:,} events kept ({s2['events_dropped_post_cutoff']:,} dropped), max kept hour {s2['max_obs_event_hour']:.1f}, {s2['installs_hidden_post_cutoff']:,} post-cutoff app installs hidden, target equals generator ground truth in {pct(s2['target_matches_generator_truth'], 1)}; split {s2['split_sizes']}.

""")
o.append(table({"Events kept / dropped": lambda e: f"{e['s2_cutoff']['events_kept']} / {e['s2_cutoff']['events_dropped']}",
                "Install visible": lambda e: e["s2_cutoff"]["app_install_visible"],
                "Later orders (day)": lambda e: e["s2_cutoff"]["actual_later_orders_days"] or "none", "Target Y": lambda e: e["s2_cutoff"]["target_y"]}))
o.append(f"""
### Stage 3: features
{s3['tabular_friction_features']} tabular/friction features, {s3['model_matrix_columns']} model columns; mean {s3['mean_events_48h']:.1f} events in 48h, {pct(s3['share_app_installed_48h'])} installed the app within 48h, {pct(s3['share_late'], 0)} late, {pct(s3['share_issue_reported'], 0)} reported an issue.

""")
o.append(table({k: (lambda e, k=k: e["s3_features"][k]) for k in ("category_breadth", "app_installed_48h", "n_events_48h", "browse_depth", "sla_delta_hours", "support_contacts_48h")}))
o.append(f"""
### Stage 4: Markov path likelihood
Train mean log-likelihood 1st/2nd order {s4['train_mean_ll_1st']:.3f} / {s4['train_mean_ll_2nd']:.3f}; AUC alone {s4['auc_1st_alone']:.3f} / {s4['auc_2nd_alone']:.3f} (below 0.5: inverse signal).

""")
o.append(table({"LL 1st-order": lambda e: f"{e['s4_markov']['ll1']:.3f}", "LL 2nd-order": lambda e: f"{e['s4_markov']['ll2']:.3f}",
                "vs train mean": lambda e: f"{e['s4_markov']['ll1'] - e['s4_markov']['train_mean_ll1']:+.3f}"}))
o.append(f"""
### Stage 5: SASRec sequence tower
{s5['params']:,} parameters, {s5['epochs']} epochs, next-action CE {s5['ce_first_epoch']:.2f} to {s5['ce_last_epoch']:.2f}, next-action accuracy {pct(s5['next_action_acc_test'])} on test; 32-d embedding.

""")
o.append(table({"||z_seq||": lambda e: f"{e['s5_sasrec']['z_norm']:.2f}"}))
o.append(f"""
### Stage 6: GPU XGBoost + calibration ({s6['calibration']})
ROC-AUC {s6['roc_auc']:.3f}, PR-AUC {s6['pr_auc']:.3f}, Brier {s6['brier']:.3f}, ECE {s6['ece_calibrated']:.4f} (raw {s6['ece_raw']:.4f}), {s6['boosting_rounds']} boosting rounds; tabular-only AUC {s6['tabular_only_auc']:.3f} vs hybrid {s6['hybrid_auc']:.3f}.

""")
o.append(table({"Margin f(x)": lambda e: f"{e['s6_score']['margin']:+.2f}", "p raw": lambda e: pct(e["s6_score"]["p_raw"]), "p calibrated": lambda e: pct(e["s6_score"]["p_calibrated"])}))
fmt = lambda lst: "<br>".join(f"{d['label']} ({d['phi']:+.2f})" for d in lst[:2]) or "-"
o.append(f"""
### Stage 7: TreeSHAP
Additivity max error {s7['additivity_max_err']:.1e}; friction index p50 / p90 = {s7['friction_index_p50']:.3f} / {s7['friction_index_p90']:.3f}; top global driver: {s7['top_features'][0]['label']}.

""")
o.append(table({"Friction index": lambda e: f"{e['s7_shap']['friction_index']:.3f}", "Affinity index": lambda e: f"{e['s7_shap']['affinity_index']:.3f}",
                "Top positive": lambda e: fmt(e["s7_shap"]["positive"]), "Top negative": lambda e: fmt(e["s7_shap"]["negative"])}))
o.append(f"""
### Stage 8: policy with margin guardrail
Repeat lift {s8['repeat_lift_pct']:.1f}% (blanket {s8['blanket_lift_pct']:.1f}%), net CM ${s8['net_cm_policy']:,.0f} (blanket ${s8['net_cm_blanket']:,.0f}), subsidy saved ${s8['subsidy_saved']:,.0f}, {pct(s8['guardrail_share'], 0)} guardrail fallbacks, A/B size {s8['ab_n_per_arm']:,} per arm. Action mix: {', '.join(f'{k} {pct(v, 0)}' for k, v in s8['action_share'].items())}.

""")
o.append(table({"Quadrant": lambda e: e["s8_policy"]["quadrant"], "Matrix action": lambda e: e["s8_policy"]["planned_action"],
                "Final action": lambda e: e["s8_policy"]["action"], "E[dCM] $": lambda e: f"{e['s8_policy']['expected_dcm']:.2f}"}))
o.append(f"""
### Stage 9: Qwen3-VL message ({s9['source_counts']['llm']} from LLM, {s9['source_counts']['template']} template fallbacks)
""" + "\n".join(f"- **{L[e['id']]}**: {e['s9_llm']['text']}" for e in EX) + "\n")
block = "".join(o)

shots = sorted((ROOT / "outputs/screenshots").glob("*.png"))
gal = "\n### Streamlit screenshots\n\n" + "\n".join(f"![{p.stem}](outputs/screenshots/{p.name})" for p in shots) + "\n"
rd = ROOT / "README.md"
t = rd.read_text(encoding="utf-8")
a, b = t.index("<!-- FLOW:START -->"), t.index("<!-- FLOW:END -->")
rd.write_text(t[:a] + "<!-- FLOW:START -->\n" + block + gal + t[b:], encoding="utf-8")
print("README updated,", len(shots), "screenshots")


# ---------------------------------------------------------------- model comparison + architecture blocks
def _swap(text, tag, body):
    a, b = text.index(f"<!-- {tag}:START -->"), text.index(f"<!-- {tag}:END -->")
    return text[:a] + f"<!-- {tag}:START -->\n" + body + "\n" + text[b:]


def comparison_block():
    mc = json.loads((ROOT / "outputs/metrics/model_comparison.json").read_text())
    M = {r["model"]: r for r in mc["models"]}
    P = {r["policy"]: r for r in mc["policies"]}
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    best = max((r for r in mc["models"] if r["roc_auc"] > 0.5), key=lambda r: r["roc_auc"])
    rows = "".join(
        f"| {'**' + r['model'] + '**' if 'Platt' in r['model'] and r['model'].startswith('Hybrid') else r['model']} | {r['stage']} | {f(r['roc_auc'])} | {f(r['pr_auc'])} | {r['top_decile_lift']:.2f}x | {f(r['brier'])} | {f(r['ece'], 4)} | {r['note']} |\n"
        for r in mc["models"])
    prow = "".join(f"| {r['policy']} | {r['repeat_lift_pct']:.1f}% | ${r['net_cm']:,.0f} | ${r['subsidy_saved']:,.0f} | {r['note']} |\n" for r in mc["policies"])
    hyb, lr, sas = M["Hybrid two-tower + Platt"], M["Logistic regression (tabular)"], M["XGBoost SASRec embedding only"]
    mk1, mk2 = M["Markov 1st-order LL"], M["Markov 2nd-order LL"]
    raw, iso = M["Hybrid two-tower, raw GBDT"], M["Hybrid two-tower + Isotonic"]
    gp, ng = P["Propensity x Friction + margin guardrail"], P["Propensity x Friction, no guardrail"]
    bn = P["Blanket Replenishment_Nudge"]
    return f"""All rows are scored on the same out-of-time test cohort. Generated from `outputs/metrics/model_comparison.json` (written by `run_end_to_end.py`).

### Metric guide
| Metric | Meaning | Good direction | Use here |
|---|---|---|---|
| ROC-AUC | chance a random repeater is ranked above a random non-repeater (0.5 = chance) | higher | overall ranking quality |
| PR-AUC | area under precision-recall; compare with the base rate | higher | ranking when repeaters are a minority |
| Top-decile lift | repeat rate in the top 10% of scores divided by the overall rate | higher | targeting efficiency |
| Brier | mean squared error of the probabilities | lower | accuracy of probabilities |
| ECE | weighted gap between predicted and observed rates in 10 bins | lower | calibration |
| Net CM | expected contribution margin after incentive and channel cost | higher | policy value |

### Predictive models
| Model | Stage | ROC-AUC | PR-AUC | Top-decile lift | Brier | ECE | Note |
|---|---|---|---|---|---|---|---|
{rows}
Bold = production configuration. Markov rows are rank scores, not probabilities, so Brier and ECE are not defined.

### How to read the comparison
- **Baselines.** The constant base-rate model sits at {f(M['Base rate (no model)']['roc_auc'], 2)} AUC. Both Markov scores are **below 0.5** ({f(mk1['roc_auc'])} and {f(mk2['roc_auc'])}): customers who follow typical paths are *less* likely to return, so typicality is an inverse signal. It is still useful as a feature because trees can use the direction.
- **Tabular signal dominates.** Logistic regression ({f(lr['roc_auc'])}), tabular XGBoost ({f(M['XGBoost tabular-only']['roc_auc'])}) and the hybrid ({f(hyb['roc_auc'])}) are within about {max(lr['roc_auc'], hyb['roc_auc']) - min(lr['roc_auc'], hyb['roc_auc']):.3f} AUC. The synthetic relationships are close to additive, so a linear model keeps up. The best single row is *{best['model']}*.
- **Sequence tower.** SASRec embeddings alone reach {f(sas['roc_auc'])} AUC ({f(sas['pr_auc'])} PR-AUC), so the sequence carries real signal, but adding it to the tabular counts does **not** raise AUC. Expect more value from real clickstreams with richer order effects; keep the tower because it is label-free and cheap.
- **Calibration.** Raw GBDT ECE is {f(raw['ece'], 4)}; Platt gives {f(hyb['ece'], 4)}; isotonic gives {f(iso['ece'], 4)} with PR-AUC {f(iso['pr_auc'])} (ties from the step function). Platt is the default because it keeps ranking and improves ECE slightly.
- **Recommendation.** Ship the hybrid for the explanation stack (SHAP, friction index, embeddings), but keep logistic regression as the standing benchmark: if a future model does not beat it on real data, prefer the simpler one.

### Policy comparison (same {s2['split_sizes']['test']:,} test customers)
| Policy | Repeat lift | Net CM | Subsidy saved | Note |
|---|---|---|---|---|
{prow}
- The **guardrail policy earns ${gp['net_cm']:,.0f}**, which is ${gp['net_cm'] - bn['net_cm']:,.0f} more than the best blanket policy and ${gp['net_cm'] - ng['net_cm']:,.0f} more than the same router without the guardrail.
- Blanket actions give the most lift ({bn['repeat_lift_pct']:.0f}% for the nudge) but spend on everyone; the guardrail trades some lift ({gp['repeat_lift_pct']:.1f}%) for margin and avoided discount subsidy (${gp['subsidy_saved']:,.0f}).
- **Caveat:** per-action lifts and costs are assumptions in `configs/config.yaml`, so all lift and margin figures are simulated. Confirm them with a holdout A/B before acting.

### Model catalogue
| # | Model | Role | Framework | Input -> output |
|---|---|---|---|---|
| 1 | Markov 1st/2nd order | baseline and 2 features | PyTorch CUDA tensors | token path -> mean log-likelihood |
| 2 | SASRec | sequence tower | PyTorch CUDA, bf16 | tokens -> 32-d embedding |
| 3 | Logistic regression | linear benchmark | scikit-learn | tabular -> probability |
| 4 | XGBoost tabular-only | tower 1 ablation | XGBoost CUDA | tabular + friction -> probability |
| 5 | XGBoost hybrid | production scorer | XGBoost CUDA | tab + z_seq + Markov -> margin |
| 6 | LightGBM hybrid | CPU fallback | LightGBM | same features -> probability |
| 7 | Platt / isotonic | calibration | scikit-learn | margin -> calibrated probability |
| 8 | TreeSHAP | explainer | XGBoost `pred_contribs` | features -> per-feature contributions |
| 9 | Router + guardrail | decision policy | NumPy rules | propensity, friction, margin, pLTV -> action |
| 10 | Qwen3-VL-30B-A3B | message writer | local OpenAI-compatible server | action + drivers -> copy |
"""


t = rd.read_text(encoding="utf-8")
arch = (ROOT / "scripts/readme_static_arch.md").read_text(encoding="utf-8")
t = _swap(t, "ARCH", arch)
t = _swap(t, "CMP", comparison_block())
rd.write_text(t, encoding="utf-8")
print("architecture and comparison blocks updated")
