"""5-tab Streamlit workbench: overview+math, data/leakage, model diagnostics, live simulator, policy/ROI."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

import flow_tab  # noqa: E402
from src.data.schema import AFFINITY_TOKENS, DOMAIN_TOKENS, FRICTION_TOKENS, PredictRequest  # noqa: E402
from src.policy.activation_engine import ACTIONS, QUADRANTS, ActivationEngine  # noqa: E402
from src.policy.uplift_simulator import ab_sample_size, simulate  # noqa: E402
from src.utils.config import METRICS, MODELS, PLOTS, load_config  # noqa: E402
from src.utils.gpu_manager import gpu_info  # noqa: E402

st.set_page_config(page_title="Onboarding-to-Habit Activation", layout="wide", page_icon=":bar_chart:")
C = {"blue": "#2f6fdf", "orange": "#e8833a", "grey": "#8a94a6", "green": "#2a9d6f", "red": "#d1495b"}
cfg = load_config()


@st.cache_resource(show_spinner="Loading GPU models...")
def get_predictor():
    from src.inference import Predictor
    return Predictor()


@st.cache_data
def jload(name):
    p = METRICS / name
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def cload(name):
    p = METRICS / name
    if not p.exists():
        return None
    return pd.read_parquet(p) if name.endswith(".parquet") else pd.read_csv(p)


if not (MODELS / "manifest.json").exists():
    st.error("No artifacts found. Run `python run_end_to_end.py` first.")
    st.stop()

pred = get_predictor()
rep, pol, audit = jload("evaluation_report.json"), jload("policy_report.json"), jload("leakage_audit.json")

with st.sidebar:
    st.header("System")
    gi = gpu_info()
    st.write(f"**GPU:** {gi['device']}")
    if gi["cuda_available"]:
        st.write(f"VRAM {gi['vram_used_gb']}/{gi['vram_total_gb']} GB · cc {gi['compute_capability']}")
    llm = pred.llm.health()
    st.write("**Qwen3-VL:** " + ("online" if llm.get("model_loaded") else ("server up, model not loaded" if llm["online"] else "offline (template fallback)")))
    st.caption(llm["base_url"])
    api = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")
    try:
        ok = requests.get(f"{api}/api/v1/health", timeout=1).ok
    except Exception:
        ok = False
    st.write(f"**Flask API:** {'online' if ok else 'not running'} ({api})")
    st.caption(f"Model version {pred.manifest['version']} · {pred.manifest['backend']}")

st.title("Onboarding-to-Habit Conversion")
st.caption("Second-order activation: calibrated 60-day repeat propensity, SHAP friction drivers, guardrail policy, local Qwen3-VL journeys")

t1, t2, t3, t4, t5, t6 = st.tabs(["1 Overview & Math", "2 Data & Leakage", "3 Model Diagnostics", "4 Customer Simulator", "5 Policy & ROI", "6 End-to-End Flow"])

# ------------------------------------------------------------------ TAB 1
with t1:
    c = st.columns(4)
    c[0].metric("ROC-AUC (test, out-of-time)", f"{rep['roc_auc']:.3f}")
    c[1].metric("PR-AUC", f"{rep['pr_auc']:.3f}", f"base rate {rep['base_rate']:.1%}")
    c[2].metric("ECE", f"{rep['ece']:.3f}")
    c[3].metric("Simulated 60d repeat lift", f"{pol['repeat_lift_pct']:.1f}%", "target +8-14% (assumed effects)")
    st.info("Lift figures come from an offline simulation with *assumed* per-action effect sizes (see config `policy.actions`); "
            "the logged data contains no counterfactual. Validate with the holdout A/B in Tab 5.")
    st.graphviz_chart("""
    digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", fontname=Helvetica];
      A [label="First order T0\\n+ friction metrics"]; B [label="Clickstream\\n(T0, T0+48h]"];
      C [label="Cutoff guard\\n+ target (T0+48h, T0+60d]"]; D [label="Tower 1: tabular\\nfeatures"];
      E [label="Tower 2: SASRec\\n(GPU, bf16) z_seq"]; F [label="Markov LL\\n(GPU)"]; G [label="XGBoost (CUDA)\\n+ calibration"];
      H [label="TreeSHAP\\nfriction index"]; I [label="Propensity x Friction\\nrouter + margin guardrail"]; J [label="Qwen3-VL journey\\n(offline template fallback)"];
      A->C; B->C; C->D; C->E; C->F; D->G; E->G; F->G; G->H; G->I; H->I; I->J; H->J; }
    """)
    st.subheader("Mathematical formulation")
    st.latex(r"\mathcal W_{obs}=[T_0,\,T_0+\Delta t],\ \Delta t=48\text{h};\qquad \mathcal W_{target}=(T_0+\Delta t,\,T_0+60\text{d}]")
    st.latex(r"Y_i=\mathbb I\!\left(\exists\,o_{i,2}:\ t(o_{i,2})\in\mathcal W_{target}\right)")
    st.latex(r"\hat P_{uv}=\frac{N_{uv}+\alpha}{\sum_{w\in\mathcal V}(N_{uw}+\alpha)},\quad \mathcal L_{Markov}(S_{1:L})=\frac1{L-1}\sum_{t=1}^{L-1}\log\hat P_{S_t,S_{t+1}}")
    st.latex(r"\mathbf E_t=\mathbf e_{s_t}+\mathbf p_t,\quad \mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V,\quad M_{jk}=-\infty\cdot\mathbb I(k>j)")
    st.latex(r"\mathcal L_{seq}=-\sum_{t=1}^{L-1}\log\hat p(s_{t+1}\mid s_{\le t}),\qquad \mathbf z_i^{seq}\in\mathbb R^{32}")
    st.latex(r"\mathbf x_i=[\mathbf x_i^{tab}\parallel\mathbf x_i^{friction}\parallel\mathbf z_i^{seq}],\quad f(\mathbf x_i)=\sum_{m=1}^M\eta\,h_m(\mathbf x_i),\quad \hat p_i=\sigma(a f(\mathbf x_i)+b)")
    st.latex(r"\mathrm{ECE}=\sum_{b=1}^B\frac{|B_b|}{N}\,\big|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\big|")
    st.latex(r"f(\mathbf x_i)=\phi_0+\sum_{j=1}^D\phi_{i,j},\qquad \Phi_i^{friction}=\sum_{j\in\mathcal F_{friction}}\max(0,-\phi_{i,j})")
    st.latex(r"\mathbb E[\Delta CM_i(a)]=\big(\hat p_i(a)-\hat p_i(0)\big)\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)")

# ------------------------------------------------------------------ TAB 2
with t2:
    st.subheader("Leakage guardrails")
    c = st.columns(4)
    c[0].metric("Events (raw 7d)", f"{audit['raw_events']:,}")
    c[1].metric("Events kept (<=48h)", f"{audit['obs_events']:,}")
    c[2].metric("Max kept event hour", f"{audit['max_obs_event_hour']:.1f}")
    c[3].metric("Post-cutoff installs hidden", f"{audit['installs_hidden_post_cutoff']:,}")
    h = audit["raw_event_hour_hist"]
    e = np.array(h["edges"])
    fig = go.Figure(go.Bar(x=e[:-1] + 2, y=h["counts"], marker_color=[C["blue"] if x < 48 else C["grey"] for x in e[:-1]], width=3.6))
    fig.add_vline(x=48, line_dash="dash", line_color=C["red"], annotation_text="T0+48h cutoff")
    fig.update_layout(title="Raw event timing (grey = discarded before modelling)", xaxis_title="hours since T0", yaxis_title="events", height=340)
    st.plotly_chart(fig, width="stretch")
    st.caption("Split (out-of-time by T0): " + " | ".join(f"{k}: {v:,} ({audit['split_t0_ranges'][k][0][:10]} to {audit['split_t0_ranges'][k][1][:10]})" for k, v in audit["split_sizes"].items()))
    st.latex(r"\mathcal W_{obs}=[T_0,T_0+48\text{h}]\ \text{(features)}\quad\perp\quad \mathcal W_{target}=(T_0+48\text{h},T_0+60\text{d}]\ \text{(label)}")

    st.subheader("Cohort explorer")
    df = cload("cohort_features.parquet")
    dom = st.radio("Domain", ["both", "ecommerce", "hospitality"], horizontal=True)
    d = df if dom == "both" else df[df["domain"] == dom]
    a, b = st.columns(2)
    f1 = go.Figure()
    for k, g_ in d.groupby("domain"):
        f1.add_histogram(x=g_["category_breadth"], name=k, opacity=0.75, histnorm="percent")
    f1.update_layout(barmode="overlay", title="Basket / category breadth", height=320, xaxis_title="categories (first order)", yaxis_title="% customers")
    a.plotly_chart(f1, width="stretch")
    f2 = go.Figure()
    for k, g_ in d.groupby("domain"):
        unit = "h" if k == "ecommerce" else "h (check-in wait over SLA)"
        f2.add_histogram(x=g_["sla_delta_hours"].clip(upper=g_["sla_delta_hours"].quantile(0.99)), name=f"{k} [{unit}]", opacity=0.75, histnorm="percent", nbinsx=40)
    f2.update_layout(barmode="overlay", title="Delivery / check-in SLA delta", height=320, xaxis_title="actual - promised (hours)", yaxis_title="% customers")
    b.plotly_chart(f2, width="stretch")
    r = d.groupby(pd.cut(d["sla_delta_z"], [-3, 0, 0.25, 0.5, 1, 2, 7]), observed=True)["y"].agg(["mean", "size"]).reset_index()
    r["sla_delta_z"] = r["sla_delta_z"].astype(str)
    f3 = go.Figure(go.Bar(x=r["sla_delta_z"], y=r["mean"], marker_color=C["orange"]))
    f3.update_layout(title="60-day repeat rate by normalised delay (higher delay => lower repeat)", height=300, yaxis_tickformat=".0%")
    st.plotly_chart(f3, width="stretch")
    st.dataframe(d.drop(columns=["y"]).describe().T.round(3), width="stretch")

# ------------------------------------------------------------------ TAB 3
with t3:
    c = st.columns(5)
    for col, (k, lab) in zip(c, [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("brier", "Brier"), ("ece", "ECE (calibrated)"), ("top_decile_lift", "Top-decile lift")]):
        col.metric(lab, f"{rep[k]:.3f}")
    cv = jload("curves.json")
    a, b = st.columns(2)
    f = go.Figure(go.Scatter(x=cv["recall"], y=cv["precision"], mode="lines", line_color=C["blue"]))
    f.update_layout(title=f"Precision-Recall (AP {rep['pr_auc']:.3f})", xaxis_title="recall", yaxis_title="precision", height=330)
    a.plotly_chart(f, width="stretch")
    f = go.Figure(go.Scatter(x=cv["fpr"], y=cv["tpr"], mode="lines", line_color=C["blue"]))
    f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color=C["grey"]))
    f.update_layout(title=f"ROC (AUC {rep['roc_auc']:.3f})", xaxis_title="FPR", yaxis_title="TPR", height=330)
    b.plotly_chart(f, width="stretch")
    a, b = st.columns(2)
    cb, cbu = cload("calibration_bins.csv"), cload("calibration_bins_uncalibrated.csv")
    f = go.Figure()
    f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color=C["grey"]))
    f.add_scatter(x=cbu["conf"], y=cbu["acc"], mode="lines+markers", name=f"raw (ECE {rep['ece_uncalibrated']:.3f})", line_color=C["grey"])
    f.add_scatter(x=cb["conf"], y=cb["acc"], mode="lines+markers", name=f"{rep['calibration']} (ECE {rep['ece']:.3f})", line_color=C["blue"])
    f.update_layout(title="Reliability diagram", xaxis_title="predicted", yaxis_title="observed", height=340)
    a.plotly_chart(f, width="stretch")
    dl = cload("decile_lift.csv")
    f = go.Figure(go.Bar(x=dl["decile"], y=dl["lift"], marker_color=C["orange"]))
    f.add_hline(y=1, line_dash="dash", line_color=C["grey"])
    f.update_layout(title="Decile lift (1 = highest score)", xaxis_title="decile", yaxis_title="lift vs base rate", height=340)
    b.plotly_chart(f, width="stretch")

    st.subheader("Tower ablation (test ROC-AUC)")
    ab = rep["ablation"]
    f = go.Figure(go.Bar(x=list(ab.keys()), y=list(ab.values()), marker_color=C["blue"]))
    f.add_hline(y=0.5, line_dash="dash", line_color=C["grey"])
    f.update_layout(height=300, yaxis_range=[0.3, 0.8])
    st.plotly_chart(f, width="stretch")
    st.caption("Markov-only AUC below 0.5 means the typicality score is *inversely* related to repeat (high-habit users take less typical paths); it is a weak, direction-reversed signal.")

    emb = cload("embedding_2d.parquet")
    f = go.Figure(go.Scattergl(x=emb["x"], y=emb["y"], mode="markers", marker=dict(size=4, color=emb["repeat"], colorscale=[[0, C["grey"]], [1, C["orange"]]], opacity=0.6),
                               text=emb["domain"]))
    f.update_layout(title=f"{emb['method'].iloc[0]} of SASRec embeddings z_seq (orange = repeated within 60d)", height=420)
    st.plotly_chart(f, width="stretch")
    a, b = st.columns(2)
    sg = cload("shap_global.csv").head(15).iloc[::-1]
    f = go.Figure(go.Bar(x=sg["mean_abs_phi"], y=sg["label"], orientation="h", marker_color=[{"friction": C["red"], "affinity": C["green"]}.get(g_, C["grey"]) for g_ in sg["group"]]))
    f.update_layout(title="Global SHAP importance (red friction, green affinity)", height=460)
    a.plotly_chart(f, width="stretch")
    cs = cload("cohort_stability.csv")
    f = go.Figure()
    f.add_scatter(x=cs["month"], y=cs["auc"], name="AUC", line_color=C["blue"])
    f.add_scatter(x=cs["month"], y=cs["psi"], name="PSI vs train", yaxis="y2", line_color=C["orange"])
    f.update_layout(title="Cohort stability (test months)", height=460, yaxis2=dict(overlaying="y", side="right"))
    b.plotly_chart(f, width="stretch")
    st.subheader("Executive diagnostic")
    if st.button("Generate with Qwen3-VL"):
        r = pred.llm.diagnose({k: rep[k] for k in ("pr_auc", "roc_auc", "brier", "ece", "base_rate", "top_decile_lift")} | {"policy_lift_pct": pol["repeat_lift_pct"], "net_cm": pol["net_cm_policy"]})
        st.write(r["text"])
        st.caption(f"source: {r['source']}")
    else:
        st.write(rep["llm_diagnostic"]["text"])
        st.caption(f"source: {rep['llm_diagnostic']['source']} (generated at training time)")

# ------------------------------------------------------------------ TAB 4
with t4:
    st.latex(r"\hat p_i=\sigma(a f(\mathbf x_i)+b),\qquad f=\phi_0+\sum_j\phi_{i,j}")
    L, R = st.columns([1, 2])
    with L:
        domain = st.selectbox("Domain", ["ecommerce", "hospitality"])
        eco = domain == "ecommerce"
        value = st.slider("First-order value", 10.0, 600.0, 60.0 if eco else 240.0)
        breadth = st.slider("Category breadth" if eco else "Services booked", 1, 10, 2)
        disc = st.slider("Discount used", 0.0, 0.6, 0.1)
        margin = st.slider("Margin %", 0.1, 0.6, 0.3 if eco else 0.45)
        prom = 72.0 if eco else 0.25
        delay = st.slider("Delivery delay vs promise (h)" if eco else "Check-in wait over SLA (min)", 0.0, 96.0 if eco else 90.0, 0.0)
        issue = st.checkbox("Issue reported", False)
        inst = st.checkbox("App installed", True)
        inst_h = st.slider("App install hour (after T0)", 0.0, 72.0, 6.0, help="installs after 48h are ignored by the cutoff guard") if inst else None
        toks = DOMAIN_TOKENS[domain]
        seq0 = pd.DataFrame({"action": ["app_open", "search", "view_product"] if eco else ["app_open", "view_booking", "view_amenities"],
                             "hours_since_t0": [1.0, 3.0, 8.0]})
        seq = st.data_editor(seq0, num_rows="dynamic", column_config={"action": st.column_config.SelectboxColumn(options=toks, required=True),
                                                                      "hours_since_t0": st.column_config.NumberColumn(min_value=0.0, max_value=168.0)}, width="stretch")
        st.caption("Events with hours_since_t0 > 48 are discarded (cutoff guard).")
        name = st.text_input("Customer first name", "Alex")
    req = PredictRequest(domain=domain, customer_name=name, order_value=value, n_items=breadth, category_breadth=breadth,
                         discount_frac=disc, margin_pct=margin, promised_hours=prom, actual_hours=prom + (delay if eco else delay / 60.0),
                         issue_reported=int(issue), app_install_hour=inst_h,
                         events=[{"action": a_, "hours_since_t0": float(h_)} for a_, h_ in zip(seq["action"], seq["hours_since_t0"]) if isinstance(a_, str)])
    res = pred.score([req])[0]
    wf = pred.waterfall(0, 10)
    with R:
        c = st.columns(4)
        c[0].metric("60-day repeat propensity", f"{res['propensity_60d']:.1%}")
        c[1].metric("Friction index", f"{res['friction_index']:.2f}")
        c[2].metric("Markov LL (1st)", f"{res['markov_ll_1st']:.2f}")
        c[3].metric("Expected net CM", f"{res['expected_net_cm']:.2f}")
        st.success(f"**{QUADRANTS[res['guardrail_cohort']]}** → action **{res['action']}**" + (" (margin guardrail fallback)" if res["guardrail_applied"] else ""))
        f = go.Figure(go.Waterfall(orientation="h", y=wf["label"], x=wf["phi"], base=res["shap_base_value"],
                                   increasing=dict(marker_color=C["green"]), decreasing=dict(marker_color=C["red"]),
                                   measure=["relative"] * len(wf), text=[f"{v:+.2f}" for v in wf["phi"]]))
        f.update_layout(title=f"SHAP waterfall (log-odds; base {res['shap_base_value']:.2f})", height=420, yaxis=dict(autorange="reversed"))
        st.plotly_chart(f, width="stretch")
        a, b = st.columns(2)
        a.write("**Positive drivers (raise repeat odds)**")
        for x in res["drivers"]["positive"]:
            a.write(f"+ {x['label']} ({x['phi']:+.2f})")
        b.write("**Negative drivers (lower repeat odds)**")
        for x in res["drivers"]["negative"]:
            b.write(f"− {x['label']} ({x['phi']:+.2f})")
        st.subheader("Qwen3-VL Journey Studio")
        m1, m2 = st.columns(2)
        if m1.button("Generate personalised message"):
            st.session_state["msg"] = pred.message_for(req, res)
        if m2.button("Generate 4-step journey"):
            pos = [x["label"] for x in res["drivers"]["positive"]]
            neg = [x["label"] for x in res["drivers"]["negative"]]
            st.session_state["jr"] = pred.llm.journey(domain, pos, neg)
        if "msg" in st.session_state:
            st.info(st.session_state["msg"]["text"])
            st.caption(f"source: {st.session_state['msg']['source']} · {st.session_state['msg']['latency_ms']} ms")
        if "jr" in st.session_state:
            st.text(st.session_state["jr"]["text"])
            st.caption(f"source: {st.session_state['jr']['source']}")

# ------------------------------------------------------------------ TAB 5
with t5:
    st.latex(r"\mathbb E[\Delta CM_i(a)]=\big(\hat p_i(a)-\hat p_i(0)\big)\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)")
    ts = cload("test_scores.parquet")
    pc = cfg["policy"]
    L, R = st.columns([1, 2])
    with L:
        p_hi = st.slider("Propensity threshold τ_p", 0.1, 0.8, float(pc["p_high"]), 0.01)
        f_hi = st.slider("Friction threshold τ_Φ", 0.0, 0.5, float(pc["friction_high"]), 0.01)
        gamma = st.slider("Min margin guardrail γ ($)", 0.0, 10.0, float(pc["min_margin"]), 0.25)
        ov = {"p_high": p_hi, "friction_high": f_hi, "min_margin": gamma, "actions": {}}
        mat = {}
        with st.expander("Quadrant → action matrix"):
            for q, lab in QUADRANTS.items():
                mat[q] = st.selectbox(lab, ACTIONS, index=ACTIONS.index(pc["matrix"][q]), key=f"m_{q}")
        ov["matrix"] = mat
        with st.expander("Action assumptions"):
            for a_ in ACTIONS:
                x = pc["actions"][a_]
                ov["actions"][a_] = {"rel_lift": st.number_input(f"{a_} relative lift", value=float(x["rel_lift"]), step=0.01, key=f"l_{a_}"),
                                     "incentive_cost": st.number_input(f"{a_} incentive $", value=float(x["incentive_cost"]), step=0.5, key=f"i_{a_}"),
                                     "channel_cost": st.number_input(f"{a_} channel $", value=float(x["channel_cost"]), step=0.05, key=f"c_{a_}")}
    sim = simulate(ActivationEngine(pc, ov), ts)
    dec = sim.pop("decisions")
    with R:
        c = st.columns(4)
        c[0].metric("60d repeat lift", f"{sim['repeat_lift_pct']:.1f}%", f"blanket {sim['blanket_repeat_lift_pct']:.1f}%")
        c[1].metric("Net contribution margin", f"${sim['net_cm_policy']:,.0f}", f"{sim['net_cm_policy'] - sim['net_cm_blanket']:+,.0f} vs blanket")
        c[2].metric("Discount subsidy saved", f"${sim['subsidy_saved']:,.0f}")
        c[3].metric("Guardrail fallbacks", f"{sim['guardrail_share']:.0%}")
        ba = pd.DataFrame(sim["by_action"])
        f = go.Figure(go.Bar(x=ba["action"], y=ba["n"], marker_color=C["blue"], text=[f"${v:,.0f}" for v in ba["expected_dcm"]]))
        f.update_layout(title="Customers per action (label = expected net CM)", height=300)
        st.plotly_chart(f, width="stretch")
        q = dec.groupby("quadrant").agg(n=("action", "size"), net_cm=("expected_dcm", "sum")).reset_index()
        q["quadrant"] = q["quadrant"].map(QUADRANTS)
        st.dataframe(q.round(1), width="stretch", hide_index=True)
        grid = cload("policy_roi_grid.csv").pivot_table(index="friction_high", columns="p_high", values="net_cm")
        f = go.Figure(go.Heatmap(z=grid.values, x=[f"{c_:.2f}" for c_ in grid.columns], y=[f"{c_:.2f}" for c_ in grid.index], colorscale="Blues"))
        f.update_layout(title="Net CM across thresholds (default assumptions)", xaxis_title="τ_p", yaxis_title="τ_Φ", height=340)
        st.plotly_chart(f, width="stretch")
    st.subheader("A/B holdout sample-size calculator")
    st.latex(r"n=\frac{2\,(z_{1-\alpha/2}+z_{1-\beta})^2\,\bar p(1-\bar p)}{(p_1-p_0)^2}\ \text{per arm}")
    a, b, c_, d_ = st.columns(4)
    p0 = a.number_input("Baseline 60d repeat rate", 0.01, 0.9, float(sim["baseline_repeat_rate"]), 0.01)
    mde = b.number_input("Relative lift to detect", 0.01, 1.0, 0.08, 0.01)
    al = c_.number_input("alpha", 0.001, 0.2, 0.05, 0.005)
    pw = d_.number_input("power", 0.5, 0.99, 0.8, 0.01)
    n_arm = ab_sample_size(p0, mde, al, pw)
    st.metric("Customers per arm", f"{n_arm:,}", f"total {2 * n_arm:,}")

# ------------------------------------------------------------------ TAB 6
with t6:
    flow_tab.render()
