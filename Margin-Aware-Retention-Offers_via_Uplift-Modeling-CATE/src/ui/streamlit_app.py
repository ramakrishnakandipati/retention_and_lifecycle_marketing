"""6-tab Streamlit dashboard: policy simulator, benchmarks, quadrants, inspector + Qwen3-VL studio, methodology/API, end-to-end flow."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from src.data.feature_engineering import FEATURES, load_modeling_frame
from src.ui import flow_tab
from src.evaluation import uplift_metrics as um
from src.policy import guardrails as gr
from src.policy.llm_copywriter import audit_banner, generate_copy, llm_status
from src.policy.service import FEATURE_BOUNDS, PERSONAS, get_service, validate_features
from src.utils.config import load_config, output_dir
from src.utils.gpu_utils import cuda_info
from src.utils.math_formulas import ASSUMPTIONS, FORMULAS, QUADRANTS

st.set_page_config(page_title="Margin-Aware Retention Offers", layout="wide", page_icon="📈")
CFG = load_config()
QC = {"Persuadable": "#2a9d6f", "Sure Thing": "#e0a81e", "Lost Cause": "#8c96a3", "Sleeping Dog": "#c8413b"}
MC = {"DragonNet": "#2a6fdb", "TARNet": "#7a5cc7", "X-Learner": "#e08a1e", "DR-Learner": "#2a9d6f", "CausalForestDML": "#c8413b"}
st.markdown("""<style>
.block-container{padding-top:1.4rem} [data-testid=stMetricValue]{font-size:1.6rem}
.card{border:1px solid #d9dee5;border-radius:10px;padding:.7rem 1rem;background:#fafbfc}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models...")
def svc():
    s = get_service()
    s.load_model()
    s.population()
    return s


@st.cache_data(show_spinner=False)
def eval_artifacts():
    df = load_modeling_frame()
    te = df[df.split == "rct_test"].reset_index(drop=True)
    preds = pd.read_parquet(output_dir("data") / "rct_test_predictions.parquet")
    metrics = json.loads((output_dir("metrics") / "model_comparison.json").read_text())
    return te, preds, metrics


@st.cache_resource(show_spinner="Fitting SHAP surrogate...")
def shap_surrogate():
    import shap
    from xgboost import XGBRegressor
    s = svc()
    pop, sc = s.population(), s.population_scores()
    y = sc.loc[pop.customer_id, "tau_r"].values
    m = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=.08, n_jobs=4, verbosity=0).fit(pop[FEATURES].values, y)
    return m, shap.TreeExplainer(m)


def money(x, d=0):
    return f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}"


S = svc()
te, preds, metrics = eval_artifacts()
best = metrics["best_model"]

with st.sidebar:
    st.header("System")
    ci = cuda_info()
    st.write(f"**GPU:** {ci.get('device')}  \n**CUDA runtime:** {ci.get('cuda_runtime', 'n/a')}  \n**Best model:** {best}")
    api_url = st.text_input("Flask API URL", f"http://{os.getenv('API_HOST', '127.0.0.1')}:{os.getenv('API_PORT', '5055')}")
    ls = llm_status()
    st.write("**Local Qwen3-VL:** " + ("🟢 online" if ls["online"] else "🔴 offline (template fallback active)"))
    st.caption(f"{ls['base_url']} · {ls['model']}")

st.title("Margin-Aware Retention Offers via Uplift Modeling (CATE)")
st.caption("Send offers only where the *net contribution margin* lift is positive, reliably so (LCB), and above the margin floor.")
t1, t2, t3, t4, t5, t6 = st.tabs(["1 · Executive KPI & Policy Simulator", "2 · Uplift Curves & Model Benchmarks",
                                  "3 · Quadrants & Guardrail Explorer", "4 · Customer Inspector & Qwen3-VL Studio",
                                  "5 · Methodology & API Docs", "6 · End-to-End Flow & Metrics"])

# ------------------------------------------------------------------ TAB 1
with t1:
    c = st.columns(4)
    disc = c[0].slider("Discount depth", 5, 30, 20, 5, format="%d%%") / 100
    floor = c[1].slider("Margin floor (% of basket)", 0, 40, int(CFG["guardrails"]["margin_floor"] * 100), 1, format="%d%%") / 100
    conf = c[2].slider("LCB confidence", 80, 99, int((1 - CFG["guardrails"]["lcb_alpha"]) * 100), 1, format="%d%%") / 100
    ghost = c[3].slider("Ghost holdout", 0, 20, int(CFG["guardrails"]["ghost_holdout_pct"] * 100), 1, format="%d%%") / 100
    sim = S.simulate(disc, 1 - conf, floor, ghost)
    P = sim["policies"]
    ma, bl, ch = P["margin_aware"], P["blanket"], P["churn_only"]
    k = st.columns(4)
    k[0].metric("Incremental net margin (margin-aware)", money(ma["incremental_net_margin"]),
                f"{ma['pct_vs_baseline']:+.1f}% of baseline portfolio margin")
    k[1].metric("Cannibalized margin saved vs blanket", money(sim["cannibalization_saved_vs_blanket"]))
    k[2].metric("Campaign ROI (margin-aware)", f"{ma['roi']:.2f}x" if ma["roi"] is not None else "n/a",
                f"{sim['roi_lift_vs_blanket']:+.2f}x vs blanket")
    k[3].metric("Customers offered", f"{ma['treat_rate']:.1%}", f"{ma['treat_rate'] * sim['n_customers']:,.0f} of {sim['n_customers']:,}")
    names = {"blanket": f"Blanket {disc:.0%}", "churn_only": "Churn-risk only", "naive_uplift": "Naive uplift (τ_R>0)", "margin_aware": "Margin-aware π*"}
    tab = pd.DataFrame([{"Policy": names[k_], "Treat rate": v["treat_rate"], "Incremental net margin ($)": v["incremental_net_margin"],
                         "Incentive spend ($)": v["incentive_spend"], "Cannibalized margin ($)": v["cannibalized_margin"],
                         "ROI": v["roi"]} for k_, v in P.items()])
    a, b = st.columns([3, 2])
    fig = px.bar(tab, x="Policy", y="Incremental net margin ($)", color="Policy", text_auto=",.0f",
                 color_discrete_sequence=["#8c96a3", "#e0a81e", "#e08a1e", "#2a9d6f"], title="Portfolio incremental net margin vs sending nothing")
    fig.update_layout(showlegend=False, height=380)
    a.plotly_chart(fig, width="stretch")
    b.dataframe(tab.style.format({"Treat rate": "{:.1%}", "Incremental net margin ($)": "${:,.0f}", "Incentive spend ($)": "${:,.0f}",
                                  "Cannibalized margin ($)": "${:,.0f}", "ROI": "{:.2f}"}), hide_index=True, width="stretch")
    st.info(f"Margin-aware policy beats blanket by **{money(sim['net_margin_gain_vs_blanket'])}** and churn-only targeting by "
            f"**{money(sim['net_margin_gain_vs_churn_only'])}**. {sim['note']}")
    st.markdown("##### Validated on the randomized holdout (RCT test cohort, DR-OPE @ historical 20% discount)")
    pol = pd.DataFrame(metrics["models"][best]["test"]["policies"])
    pol = pol[["policy", "treat_rate", "dr_lift_per_customer", "lift_ci_lo", "lift_ci_hi", "roi", "cannibalized_margin"]]
    pol.columns = ["Policy", "Treat rate", "Net margin lift $/customer", "CI lo", "CI hi", "ROI", "Cannibalized $"]
    st.dataframe(pol.style.format({"Treat rate": "{:.1%}", "Net margin lift $/customer": "{:.3f}", "CI lo": "{:.3f}", "CI hi": "{:.3f}", "ROI": "{:.2f}", "Cannibalized $": "{:,.0f}"}),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ TAB 2
with t2:
    models = list(metrics["models"])
    sel = st.multiselect("Models", models, default=models)
    c1, c2 = st.columns(2)
    fq, fu = go.Figure(), go.Figure()
    for m in sel:
        cv = um.uplift_curves(preds[f"{m}__tau_margin"].values, te.net_margin.values, te.treatment.values)
        fq.add_scatter(x=cv["fraction"], y=cv["qini"], name=m, line=dict(color=MC.get(m), width=2))
        fu.add_scatter(x=cv["fraction"], y=cv["uplift"], name=m, line=dict(color=MC.get(m), width=2))
    for f_, key in ((fq, "random_qini"), (fu, "random_uplift")):
        f_.add_scatter(x=cv["fraction"], y=cv[key], name="Random", line=dict(color="black", dash="dash"))
    fq.update_layout(title="Qini curve (net margin, RCT test)", xaxis_title="Fraction targeted", yaxis_title="Cumulative incremental margin ($)", height=400)
    fu.update_layout(title="Cumulative uplift curve", xaxis_title="Fraction targeted", yaxis_title="Uplift × fraction ($)", height=400)
    c1.plotly_chart(fq, width="stretch")
    c2.plotly_chart(fu, width="stretch")
    dm = st.selectbox("Decile calibration model", models, index=models.index(best))
    dt = um.decile_table(preds[f"{dm}__tau_margin"].values, te.net_margin.values, te.treatment.values)
    fd = go.Figure()
    fd.add_bar(x=dt.decile, y=dt.pred_tau, name="Predicted τ_margin", marker_color="#2a6fdb")
    fd.add_bar(x=dt.decile, y=dt.obs_uplift, name="Observed RCT uplift", marker_color="#e08a1e", error_y=dict(type="data", array=1.96 * dt.obs_se))
    fd.update_layout(barmode="group", title="Uplift by decile (1 = highest predicted net lift)", xaxis_title="Decile", yaxis_title="$ per customer", height=380)
    st.plotly_chart(fd, width="stretch")
    rows = []
    for m, v in metrics["models"].items():
        t = v["test"]
        rows.append({"Model": m + (" ⭐" if m == best else ""), "Device": v["device"].upper(), "Train time (s)": v["train_seconds"],
                     "AUUC (margin $)": t["auuc_margin"], "Qini coef (margin $)": t["qini_margin"],
                     "Qini 95% CI": f"[{t['qini_margin_ci95'][0]:,.0f}, {t['qini_margin_ci95'][1]:,.0f}]",
                     "DR-OPE π* lift ($/cust)": t["policy_pi_star"]["dr_lift_per_customer"],
                     "corr(τ_R, truth)": t["tau_r_corr_truth"], "95% CI coverage": t["ci95_coverage_tau_r"]})
    st.dataframe(pd.DataFrame(rows).style.format({"Train time (s)": "{:.1f}", "AUUC (margin $)": "{:,.0f}", "Qini coef (margin $)": "{:,.0f}",
                                                  "DR-OPE π* lift ($/cust)": "{:.3f}", "corr(τ_R, truth)": "{:.3f}", "95% CI coverage": "{:.0%}"}),
                 hide_index=True, width="stretch")
    st.caption("Metrics on the held-out RCT test cohort; model chosen on the separate RCT validation cohort. "
               "Ground-truth columns exist only because the data is synthetic — they are never used for training.")

# ------------------------------------------------------------------ TAB 3
with t3:
    gcfg = gr.GuardrailConfig.from_config(CFG)
    pop, sc = S.population(), S.population_scores()
    n_s = st.slider("Customers plotted", 2000, 20000, 8000, 1000)
    sub = pop.sample(n_s, random_state=1)
    s2 = sc.loc[sub.customer_id]
    dec = gr.apply_guardrails(sub.customer_id, s2.tau_r.values, s2.tau_r_std.values, s2.p0.values, sub.margin_per_renewal.values,
                              sub.gross_basket_revenue.values, CFG["economics"]["default_discount"], gcfg)
    yaxis = st.radio("Y axis", ["tau_r", "tau_margin"], horizontal=True, format_func=lambda v: "Renewal uplift τ_R(x)" if v == "tau_r" else "Net margin lift τ_margin(x) ($)")
    view = st.radio("View", ["Scatter", "Density"], horizontal=True)
    if view == "Scatter":
        fig = px.scatter(dec, x="p0", y=yaxis, color="quadrant", color_discrete_map=QC, opacity=.55, hover_data=["customer_id", "action", "reasons"],
                         labels={"p0": "Baseline renewal P(R=1|T=0,x)"}, height=520)
    else:
        fig = px.density_heatmap(dec, x="p0", y=yaxis, nbinsx=60, nbinsy=60, facet_col="quadrant", color_continuous_scale="Viridis", height=520,
                                 category_orders={"quadrant": list(QC)})
    if yaxis == "tau_r":
        for yv in (gcfg.persuadable_tau_r, gcfg.sleeping_dog_tau_r):
            fig.add_hline(y=yv, line_dash="dot", line_color="gray")
    st.plotly_chart(fig, width="stretch")
    q = dec.quadrant.value_counts()
    cols = st.columns(4)
    for i, qn in enumerate(QC):
        cols[i].metric(qn, f"{q.get(qn, 0):,}", f"{(dec[(dec.quadrant == qn)].action == 'SEND_OFFER').mean() * 100:.0f}% offered" if q.get(qn, 0) else "")
    st.markdown("##### Drill-down: suppressed customers")
    dq = st.multiselect("Quadrant", list(QC), default=["Sure Thing", "Sleeping Dog"])
    sup = dec[(dec.action == "SUPPRESS") & dec.quadrant.isin(dq)]
    st.write(f"{len(sup):,} suppressed · margin NOT given away (expected cannibalization) = **{money(sup.cannibalized_margin.sum())}**")
    st.dataframe(sup[["customer_id", "quadrant", "p0", "tau_r", "tau_margin", "tau_margin_lcb", "reasons"]].sort_values("tau_margin").head(300).round(3),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ TAB 4
with t4:
    left, right = st.columns([1, 2])
    with left:
        persona = st.selectbox("Persona", list(PERSONAS) + ["Custom"])
        base = PERSONAS.get(persona, PERSONAS["Persuadable"])
        vals = {}
        for f, (lo, hi, _) in FEATURE_BOUNDS.items():
            vals[f] = st.slider(f, float(lo), float(hi), float(min(max(base[f], lo), hi)), key=f"{persona}-{f}")
        cat = st.selectbox("Favorite category", ["Beauty", "Home", "Electronics", "Grocery", "Fashion", "Wellness"],
                           index=["Beauty", "Home", "Electronics", "Grocery", "Fashion", "Wellness"].index(base["favorite_category"]))
        tier = st.selectbox("Loyalty tier", ["Bronze", "Silver", "Gold", "Platinum"], index=["Bronze", "Silver", "Gold", "Platinum"].index(base["loyalty_tier"]))
        idisc = st.slider("Offer discount", 5, 30, 20, 5, format="%d%%", key="idisc") / 100
        ighost = st.slider("Ghost holdout %", 0, 20, 0, 1, key="ig") / 100
    cust = validate_features({**vals, "favorite_category": cat, "loyalty_tier": tier, "customer_id": f"{persona.upper().replace(' ', '_')}"})
    g = gr.GuardrailConfig.from_config(CFG, ghost_holdout_pct=ighost)
    d = S.score_frame(pd.DataFrame([cust]), idisc, g).iloc[0]
    with right:
        m = st.columns(4)
        m[0].metric("Quadrant", d.quadrant)
        m[1].metric("τ_margin (net lift)", money(d.tau_margin, 2), f"LCB {money(d.tau_margin_lcb, 2)}")
        m[2].metric("τ_R / baseline P(R)", f"{d.tau_r:+.3f}", f"P0 = {d.p0:.2f}")
        m[3].metric("Decision", d.action)
        fig = go.Figure(go.Scatter(x=[d.tau_margin], y=["τ_margin"], mode="markers", marker=dict(size=14, color=QC[d.quadrant]),
                                   error_x=dict(type="data", symmetric=False, array=[d.tau_margin_hi95 - d.tau_margin], arrayminus=[d.tau_margin - d.tau_margin_lo95])))
        fig.add_vline(x=0, line_dash="dash")
        fig.update_layout(height=170, title="Net margin CATE with 95% interval", margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Guardrail decision trace**")
        trace = pd.DataFrame([
            ("τ_margin > 0", f"{d.tau_margin:.2f}", d.flag_positive_cate),
            (f"LCB({1 - g.lcb_alpha:.0%}) > τ_min ({g.tau_min})", f"{d.tau_margin_lcb:.2f}", d.flag_lcb_ok),
            (f"(M−C) ≥ {g.margin_floor:.0%}·G", f"{d.post_discount_margin_pct:.1%} of basket", d.flag_margin_floor_ok),
            (f"Not in ghost holdout ({g.ghost_holdout_pct:.0%})", "hash bucket", not (d.is_eligible and d.is_ghost_holdout)),
        ], columns=["Check", "Value", "Pass"])
        trace["Pass"] = trace["Pass"].map({True: "✅", False: "❌"})
        st.dataframe(trace, hide_index=True, width="stretch")
        st.caption("Reasons: " + d.reasons.replace("|", " · "))
        _, expl = shap_surrogate()
        sv = expl.shap_values(pd.DataFrame([cust])[FEATURES].values)[0]
        shp = pd.DataFrame({"feature": FEATURES, "shap": sv}).sort_values("shap")
        fs = px.bar(shp, x="shap", y="feature", orientation="h", color="shap", color_continuous_scale="RdYlGn", height=340,
                    title="Feature drivers of τ_R (SHAP on a surrogate of the CATE model)")
        fs.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fs, width="stretch")
    st.markdown("---")
    st.subheader("Qwen3-VL-30B-A3B-Instruct studio")
    offer_type = st.radio("Approved offer type", ["discount", "points"], horizontal=True)
    pts = st.number_input("Bonus points", 100, 5000, 500, 100) if offer_type == "points" else 0
    value = idisc if offer_type == "discount" else float(pts)
    if st.button("Generate retention copy"):
        if d.action == "SEND_OFFER" and d.quadrant == "Persuadable":
            with st.spinner("Calling local LLM..."):
                r = generate_copy(cust, offer_type, value)
            st.success(r["copy"])
            st.json({"source": r["source"], "approved_offer": r["approved_offer"], "compliance_audit": r["audit"]})
        else:
            st.warning("Copy is generated only for approved Persuadables. Decision here: " + d.action)
    up = st.file_uploader("Promo banner image to audit", type=["png", "jpg", "jpeg"])
    if up is not None and st.button("Audit banner"):
        st.image(up)
        st.json(audit_banner(up.getvalue(), offer_type, value, up.type or "image/png"))

# ------------------------------------------------------------------ TAB 5
with t5:
    st.subheader("Mathematical methodology")
    for key, f in FORMULAS.items():
        with st.expander(f["title"], expanded=key in ("cate_margin", "expected_net_lift", "activation_rule")):
            st.latex(f["latex"])
            st.caption(f["text"])
    st.subheader("Causal identification assumptions")
    for k_, v in ASSUMPTIONS.items():
        st.markdown(f"**{k_}** — {v}")
    st.subheader("Quadrant rules")
    st.table(pd.DataFrame({"Quadrant": list(QUADRANTS), "Rule": list(QUADRANTS.values())}))
    st.subheader("Live API payload tester")
    ep = st.selectbox("Endpoint", ["GET /health", "GET /api/v1/methodology", "POST /api/v1/score/single", "POST /api/v1/score/batch", "POST /api/v1/policy/simulate"])
    method, path = ep.split(" ")
    sample = {"/api/v1/score/single": {"customer": {k_: v for k_, v in PERSONAS["Persuadable"].items()}, "discount": 0.2, "generate_copy": False},
              "/api/v1/score/batch": {"customers": [PERSONAS["Persuadable"], PERSONAS["Sure Thing"], PERSONAS["Sleeping Dog"]], "discount": 0.2},
              "/api/v1/policy/simulate": {"discount": 0.15, "lcb_alpha": 0.05, "margin_floor": 0.15, "ghost_holdout_pct": 0.05}}.get(path, {})
    payload = st.text_area("JSON body", json.dumps(sample, indent=2), height=230, disabled=method == "GET")
    if st.button("Send request"):
        try:
            r = requests.request(method, api_url + path, json=json.loads(payload) if method == "POST" else None, timeout=60)
            st.write(f"HTTP {r.status_code} (live API at {api_url})")
            st.json(r.json())
        except requests.exceptions.ConnectionError:
            from src.api.app import app as flask_app
            cl = flask_app.test_client()
            r = cl.open(path, method=method, json=json.loads(payload) if method == "POST" else None)
            st.warning(f"API not reachable at {api_url}; served by the in-process Flask app instead. HTTP {r.status_code}")
            st.json(r.json)
        except Exception as e:
            st.error(str(e))

# ------------------------------------------------------------------ TAB 6
with t6:
    flow_tab.render(S, te, preds, metrics, CFG)
