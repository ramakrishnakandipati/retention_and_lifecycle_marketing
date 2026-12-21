"""Tab 6: end-to-end flow. Per stage: description + math, stage metrics, and 4 worked examples (2 per domain)."""
from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.policy.activation_engine import QUADRANTS
from src.utils.config import METRICS

C = {"blue": "#2f6fdf", "orange": "#e8833a", "grey": "#8a94a6", "green": "#2a9d6f", "red": "#d1495b"}
EX_LABEL = {"ecommerce_at_risk": "E-com / at-risk", "ecommerce_habit_prone": "E-com / habit-prone",
            "hospitality_at_risk": "Hotel / at-risk", "hospitality_habit_prone": "Hotel / habit-prone"}


def _tbl(rows: dict, ex: list[dict]) -> pd.DataFrame:
    """rows: {label: fn(example)->value}; columns = examples."""
    return pd.DataFrame({EX_LABEL[e["id"]]: [str(fn(e)) for fn in rows.values()] for e in ex}, index=list(rows))


def _tiles(items):
    cols = st.columns(len(items))
    for c, (lab, val, delta) in zip(cols, items):
        c.metric(lab, val, delta)


def _text_row(title: str, ex: list[dict], fn):
    """Long text per example, shown in 4 columns (dataframes truncate long cells)."""
    st.markdown(f"**{title}**")
    for c, e in zip(st.columns(len(ex)), ex):
        c.caption(EX_LABEL[e["id"]])
        c.markdown(fn(e))


def _pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def render():
    fr = json.loads((METRICS / "flow_report.json").read_text())
    S, O, EX = fr["stages"], fr["overall"], fr["examples"]
    rep = json.loads((METRICS / "evaluation_report.json").read_text())

    st.subheader("Overall metrics (held-out, out-of-time test cohort)")
    _tiles([("ROC-AUC", f"{O['roc_auc']:.3f}", f"E {O['roc_auc_ecommerce']:.3f} / H {O['roc_auc_hospitality']:.3f}"),
            ("PR-AUC", f"{O['pr_auc']:.3f}", f"base rate {_pct(O['base_rate'])}"),
            ("Brier / ECE", f"{O['brier']:.3f} / {O['ece']:.3f}", None),
            ("Top-decile lift", f"{O['top_decile_lift']:.2f}x", f"top-30% captures {_pct(O['top3_capture'], 0)}")])
    _tiles([("Simulated 60d repeat lift", f"{O['policy_repeat_lift_pct']:.1f}%", "assumed effect sizes"),
            ("Net contribution margin", f"${O['net_cm_policy']:,.0f}", f"{O['net_cm_vs_blanket']:+,.0f} vs blanket"),
            ("Subsidy saved", f"${O['subsidy_saved']:,.0f}", None),
            ("Pipeline runtime", f"{O['runtime_s']:.0f}s", O["gpu"])])

    st.subheader("The four worked customers")
    cards = st.columns(4)
    for c, e in zip(cards, EX):
        with c:
            st.markdown(f"**{EX_LABEL[e['id']]}**  \n#{e['customer_id']}")
            st.metric("60d repeat propensity", _pct(e["s6_score"]["p_calibrated"]))
            st.caption(f"Action: {e['s8_policy']['action']}  \nActual outcome: {'repeated' if e['s2_cutoff']['target_y'] else 'did not repeat'}")

    st.graphviz_chart("""digraph F { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname=Helvetica, fontsize=11];
      s1 [label="1 Data"]; s2 [label="2 Cutoff +\\ntarget"]; s3 [label="3 Features"]; s4 [label="4 Markov"]; s5 [label="5 SASRec"];
      s6 [label="6 GBDT +\\ncalibration"]; s7 [label="7 TreeSHAP"]; s8 [label="8 Policy"]; s9 [label="9 Qwen3-VL"];
      s1->s2->s3->s6; s2->s4->s6; s2->s5->s6; s6->s7->s8->s9; }""")

    # ---------------- stage 1
    with st.expander("Stage 1: customers, orders and clickstream", expanded=True):
        s = S["1_data"]
        st.write("First orders, 7 days of post-purchase clickstream and SLA friction for two domains. Orders after $T_0$ decide the label later.")
        _tiles([("Customers", f"{s['customers']:,}", f"E {s['ecommerce']:,} / H {s['hospitality']:,}"),
                ("Orders", f"{s['orders']:,}", None), ("Raw events (7d)", f"{s['raw_events']:,}", None),
                ("Repeat rate E / H", f"{_pct(s['repeat_rate_ecommerce'])} / {_pct(s['repeat_rate_hospitality'])}", None)])
        st.dataframe(_tbl({
            "First-order value": lambda e: f"{e['s1_data']['first_order']['value']:.0f}",
            "Items / categories": lambda e: f"{e['s1_data']['first_order']['items']} / {e['s1_data']['first_order']['categories']}",
            "Discount used": lambda e: _pct(e["s1_data"]["first_order"]["discount"], 0),
            "Channel": lambda e: e["s1_data"]["first_order"]["channel"],
            "Margin % / pLTV": lambda e: f"{_pct(e['s1_data']['first_order']['margin_pct'], 0)} / {e['s1_data']['first_order']['pltv_est']:.0f}",
            "SLA promised -> actual (h)": lambda e: f"{e['s1_data']['friction']['promised_h']:.2f} -> {e['s1_data']['friction']['actual_h']:.2f}",
            "Delay vs promise (h)": lambda e: f"{e['s1_data']['friction']['delta_h']:+.2f}",
            "Issue reported": lambda e: e["s1_data"]["friction"]["issue_reported"],
            "Raw events (7d)": lambda e: e["s1_data"]["raw_events_7d"]}, EX), width="stretch")

    # ---------------- stage 2
    with st.expander("Stage 2: T0+48h cutoff and leakage-free target", expanded=True):
        s = S["2_cutoff"]
        st.latex(r"\mathcal W_{obs}=[T_0,T_0+48\text{h}],\quad \mathcal W_{target}=(T_0+48\text{h},T_0+60\text{d}],\quad Y_i=\mathbb I(\exists\,o_{i,2}\in\mathcal W_{target})")
        _tiles([("Events kept", f"{s['obs_events']:,}", f"of {s['raw_events']:,}"),
                ("Dropped post-cutoff", f"{s['events_dropped_post_cutoff']:,}", None),
                ("Max kept hour", f"{s['max_obs_event_hour']:.1f}", "<= 48"),
                ("Installs hidden", f"{s['installs_hidden_post_cutoff']:,}", None),
                ("Target == ground truth", _pct(s["target_matches_generator_truth"], 1), None)])
        a, b = st.columns([1, 1])
        f = go.Figure(go.Bar(x=["kept (<=48h)", "dropped (>48h)"], y=[s["obs_events"], s["events_dropped_post_cutoff"]], marker_color=[C["blue"], C["grey"]]))
        f.update_layout(height=240, margin=dict(t=20, b=20), title="Event funnel")
        a.plotly_chart(f, width="stretch")
        b.write(f"Out-of-time split sizes: {s['split_sizes']}")
        st.dataframe(_tbl({
            "Events kept / dropped": lambda e: f"{e['s2_cutoff']['events_kept']} / {e['s2_cutoff']['events_dropped']}",
            "Latest kept event (h)": lambda e: f"{e['s2_cutoff']['max_kept_hour']:.1f}",
            "App install (raw hour)": lambda e: e["s2_cutoff"]["app_install_hour_raw"] if e["s2_cutoff"]["app_install_hour_raw"] is not None else "never",
            "Install visible to model": lambda e: e["s2_cutoff"]["app_install_visible"],
            "Actual later orders (day)": lambda e: e["s2_cutoff"]["actual_later_orders_days"] or "none",
            "Target Y": lambda e: e["s2_cutoff"]["target_y"]}, EX), width="stretch")

    # ---------------- stage 3
    with st.expander("Stage 3: tabular + friction features (observation window only)"):
        s = S["3_features"]
        _tiles([("Tabular/friction features", s["tabular_friction_features"], None), ("Model matrix columns", s["model_matrix_columns"], "incl. 32 z_seq + 2 Markov"),
                ("Mean events in 48h", f"{s['mean_events_48h']:.1f}", None), ("App installed <=48h", _pct(s["share_app_installed_48h"]), None),
                ("Late / issue", f"{_pct(s['share_late'], 0)} / {_pct(s['share_issue_reported'], 0)}", None)])
        keys = list(EX[0]["s3_features"])
        st.dataframe(_tbl({k: (lambda e, k=k: e["s3_features"][k]) for k in keys}, EX), width="stretch")

    # ---------------- stage 4
    with st.expander("Stage 4: GPU Markov path likelihood"):
        s = S["4_markov"]
        st.latex(r"\mathcal L_{Markov}(S_{1:L})=\frac1{L-1}\sum_{t=1}^{L-1}\log\hat P_{S_t,S_{t+1}},\quad \hat P_{uv}=\frac{N_{uv}+\alpha}{\sum_w(N_{uw}+\alpha)}")
        _tiles([("Train mean LL (1st)", f"{s['train_mean_ll_1st']:.3f}", None), ("Train mean LL (2nd)", f"{s['train_mean_ll_2nd']:.3f}", None),
                ("AUC alone (1st)", f"{s['auc_1st_alone']:.3f}", "<0.5: inverse signal"), ("AUC alone (2nd)", f"{s['auc_2nd_alone']:.3f}", None)])
        st.dataframe(_tbl({"First 10 actions (48h)": lambda e: " > ".join(a.split("@")[0] for a in e["s4_markov"]["sequence"]) or "-",
                           "LL 1st-order": lambda e: f"{e['s4_markov']['ll1']:.3f}", "LL 2nd-order": lambda e: f"{e['s4_markov']['ll2']:.3f}",
                           "vs train mean": lambda e: f"{e['s4_markov']['ll1'] - e['s4_markov']['train_mean_ll1']:+.3f}"}, EX), width="stretch")

    # ---------------- stage 5
    with st.expander("Stage 5: SASRec sequence tower (CUDA, bf16)"):
        s = S["5_sasrec"]
        st.latex(r"\mathcal L_{seq}=-\sum_{t}\log\hat p(s_{t+1}\mid s_{\le t}),\qquad \mathbf z_i^{seq}\in\mathbb R^{32}")
        _tiles([("Parameters", f"{s['params']:,}", None), ("Epochs", s["epochs"], None),
                ("Next-action CE", f"{s['ce_first_epoch']:.2f} -> {s['ce_last_epoch']:.2f}", None), ("Next-action accuracy", _pct(s["next_action_acc_test"]), "test")])
        f = go.Figure(go.Scatter(y=rep["seq_pretrain_loss"], mode="lines+markers", line_color=C["blue"]))
        f.update_layout(height=230, margin=dict(t=20, b=20), title="Pretraining loss per epoch", xaxis_title="epoch")
        st.plotly_chart(f, width="stretch")
        st.dataframe(_tbl({"||z_seq||": lambda e: f"{e['s5_sasrec']['z_norm']:.2f}", "z_seq[0:6]": lambda e: e["s5_sasrec"]["z_head"]}, EX), width="stretch")

    # ---------------- stage 6
    with st.expander("Stage 6: GPU XGBoost scorer + calibration", expanded=True):
        s = S["6_scorer"]
        st.latex(r"\mathbf x_i=[\mathbf x^{tab}\parallel\mathbf x^{friction}\parallel\mathbf z^{seq}],\quad f(\mathbf x_i)=\sum_m\eta h_m(\mathbf x_i),\quad \hat p_i=\sigma(af+b)")
        _tiles([("ROC-AUC", f"{s['roc_auc']:.3f}", None), ("PR-AUC", f"{s['pr_auc']:.3f}", None), ("Brier", f"{s['brier']:.3f}", None),
                ("ECE cal / raw", f"{s['ece_calibrated']:.4f} / {s['ece_raw']:.4f}", s["calibration"]),
                ("Tabular-only vs hybrid AUC", f"{s['tabular_only_auc']:.3f} / {s['hybrid_auc']:.3f}", f"{s['boosting_rounds']} rounds")])
        st.dataframe(_tbl({"Margin f(x) (log-odds)": lambda e: f"{e['s6_score']['margin']:+.3f}", "p raw": lambda e: _pct(e["s6_score"]["p_raw"]),
                           "p calibrated": lambda e: _pct(e["s6_score"]["p_calibrated"]),
                           "Actual outcome": lambda e: "repeated" if e["s2_cutoff"]["target_y"] else "no repeat"}, EX), width="stretch")

    # ---------------- stage 7
    with st.expander("Stage 7: TreeSHAP drivers and friction index"):
        s = S["7_shap"]
        st.latex(r"f(\mathbf x_i)=\phi_0+\sum_j\phi_{i,j},\qquad \Phi_i^{friction}=\sum_{j\in\mathcal F}\max(0,-\phi_{i,j})")
        _tiles([("Additivity max error", f"{s['additivity_max_err']:.1e}", None), ("Friction index p50 / p90", f"{s['friction_index_p50']:.3f} / {s['friction_index_p90']:.3f}", None),
                ("Top global driver", s["top_features"][0]["label"], f"{s['top_features'][0]['mean_abs_phi']:.2f} mean |phi|")])
        fmt = lambda lst: "\n".join(f"- {d['label']} ({d['phi']:+.2f})" for d in lst) or "-"
        st.dataframe(_tbl({"Friction index": lambda e: f"{e['s7_shap']['friction_index']:.3f}",
                           "Affinity index": lambda e: f"{e['s7_shap']['affinity_index']:.3f}"}, EX), width="stretch")
        _text_row("Top positive drivers (raise repeat odds)", EX, lambda e: fmt(e["s7_shap"]["positive"]))
        _text_row("Top negative drivers (lower repeat odds)", EX, lambda e: fmt(e["s7_shap"]["negative"]))

    # ---------------- stage 8
    with st.expander("Stage 8: Propensity x Friction policy with margin guardrail", expanded=True):
        s = S["8_policy"]
        st.latex(r"\mathbb E[\Delta CM_i(a)]=\big(\hat p_i(a)-\hat p_i(0)\big)\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)")
        _tiles([("Repeat lift", f"{s['repeat_lift_pct']:.1f}%", f"blanket {s['blanket_lift_pct']:.1f}%"), ("Net CM", f"${s['net_cm_policy']:,.0f}", f"blanket ${s['net_cm_blanket']:,.0f}"),
                ("Subsidy saved", f"${s['subsidy_saved']:,.0f}", None), ("Guardrail fallbacks", _pct(s["guardrail_share"], 0), None), ("A/B n per arm", f"{s['ab_n_per_arm']:,}", None)])
        f = go.Figure(go.Bar(x=list(s["action_share"]), y=[v * 100 for v in s["action_share"].values()], marker_color=C["orange"]))
        f.update_layout(height=240, margin=dict(t=20, b=20), title="Action mix (% of test customers)")
        st.plotly_chart(f, width="stretch")
        st.dataframe(_tbl({"Quadrant": lambda e: QUADRANTS[e["s8_policy"]["quadrant"]], "Matrix action": lambda e: e["s8_policy"]["planned_action"],
                           "Final action": lambda e: e["s8_policy"]["action"], "Guardrail fallback": lambda e: e["s8_policy"]["guardrail_applied"],
                           "E[dCM] ($)": lambda e: f"{e['s8_policy']['expected_dcm']:.2f}", "p -> p(a)": lambda e: f"{_pct(e['s6_score']['p_calibrated'])} -> {_pct(e['s8_policy']['p_action'])}"}, EX), width="stretch")
        st.caption("A guardrail fallback means the matrix action's expected net margin was <= the minimum, so a cheaper action was used.")

    # ---------------- stage 9
    with st.expander("Stage 9: Qwen3-VL personalised message"):
        s = S["9_llm"]
        _tiles([("Messages from LLM", s["source_counts"]["llm"], None), ("Template fallbacks", s["source_counts"]["template"], None), ("Executive diagnostic", s["diagnostic_source"], None)])
        _text_row("Generated message", EX, lambda e: f"{e['s9_llm']['text']}\n\n*source: {e['s9_llm']['source']} · {e['s9_llm']['latency_ms']} ms*")
