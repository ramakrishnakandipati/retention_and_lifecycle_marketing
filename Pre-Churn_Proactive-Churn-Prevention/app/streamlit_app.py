"""5-tab Streamlit workbench: Proactive Churn Prevention via Survival Modeling.

Run:  streamlit run app/streamlit_app.py --server.port 8501
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter
from plotly.subplots import make_subplots

from src.decision_engine.guardrails import GuardrailConfig, decide
from src.features.survival_features import DISPLAY
from src.pipeline.inference import SurvivalService
from src.utils.config import output_dir

st.set_page_config(page_title="Proactive Churn Prevention", page_icon=":bar_chart:", layout="wide")
OUT = output_dir()
QCOLOR = {"PROACTIVE_SAVE": "#2e9e5b", "SURE_THING": "#3b82c4", "WATCHLIST": "#d99a1c", "LOST_CAUSE": "#c0392b"}
PX = dict(template="plotly", height=380, margin=dict(l=10, r=10, t=45, b=10))


@st.cache_resource(show_spinner="Loading survival models...")
def get_service() -> SurvivalService:
    s = SurvivalService(OUT)
    if s.ready:
        s.load()
    return s


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    p = OUT / "metrics" / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_df(name: str, sub: str = "metrics") -> pd.DataFrame:
    p = OUT / sub / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


svc = get_service()
metrics, sim = load_json("model_comparison.json"), load_json("guardrail_simulation.json")
if not svc.ready or not metrics:
    st.title("Proactive Churn Prevention via Survival Modeling")
    st.error("No trained artifacts found. Run `python -m src.pipeline.train_and_evaluate` (or `bash run_e2e.sh`) first.")
    st.stop()

best = next(r for r in metrics["models"] if r["model"] == metrics["best_model"])
gpu = metrics.get("gpu", {})
health = svc.health()

st.title("Proactive Churn Prevention via Time-to-Event Modeling")
st.caption("Hotel loyalty & subscription retail - GPU survival models, margin guardrails, local-LLM concierge")
t1, t2, t3, t4, t5 = st.tabs(["1 Overview & Methodology", "2 Cohort Exploration", "3 Model Benchmark",
                              "4 Survival Simulator & Concierge", "5 Policy & Budget Optimizer"])

# ------------------------------------------------------------------------------------------ Tab 1
with t1:
    badge = (f":green-badge[GPU: {health['gpu'].get('name')}  ·  {health['gpu'].get('vram_free_mb')}/{health['gpu'].get('vram_total_mb')} MB free]"
             if health["gpu"]["cuda_available"] else ":orange-badge[CPU fallback]")
    llm_badge = ":green-badge[Local LLM online]" if health["llm"]["available"] else ":orange-badge[LLM offline - deterministic fallback]"
    st.markdown(f"{badge}  {llm_badge}  :blue-badge[best model: {metrics['best_model']}]")
    sp = sim.get("survival_policy", {})
    c = st.columns(4)
    c[0].metric("Tenure lift (targeted)", f"{sim.get('tenure_lift_pct', 0):.1f}%", help="Ground-truth restricted-mean-survival gain among targeted customers")
    c[1].metric("Promo spend saved vs naive", f"{sim.get('promo_spend_saved_pct', 0):.1f}%")
    c[2].metric("Uno C-index", f"{best['c_index_uno']:.3f}")
    c[3].metric("Integrated Brier Score", f"{best['ibs']:.3f}")
    st.caption("KPIs are measured on the held-out synthetic test set against its known latent hazards (not production data).")
    a, b = st.columns([1, 1])
    with a:
        st.subheader("Architecture")
        st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fa", fontname=Helvetica];
        Data [label="Synthetic episodes\\n(right-censored)"]; Feat [label="Velocity features\\n+ LLM sentiment"];
        M [label="Cox | RSF\\nXGB-GPU (Cox/AFT)\\nDeepSurv/DeepHit-GPU"]; E [label="IPCW ensemble\\n+ calibration"];
        Gd [label="Guardrail engine\\n4 quadrants"]; API [label="Flask API"]; UI [label="Streamlit"]; L [label="Local LLM\\n(offer copy)", fillcolor="#fdf1d8"];
        Data->Feat->M->E->Gd; Gd->API; Gd->UI; L->Feat; Gd->L [dir=both]; }""")
        st.subheader("Executive narrative")
        nar = load_json("executive_narrative.json")
        st.info(nar.get("text", "n/a"))
        st.caption(f"source: {nar.get('source', 'n/a')}")
    with b:
        st.subheader("Methodology")
        st.latex(r"S(t\mid\mathbf x)=P(T>t\mid\mathbf x)=\exp\!\Big(-\!\int_0^t h(u\mid\mathbf x)\,du\Big),\quad h(t\mid\mathbf x)=-\tfrac{d}{dt}\ln S(t\mid\mathbf x)")
        st.latex(r"H(t\mid\mathbf x)=\int_0^t h(u\mid\mathbf x)\,du=-\ln S(t\mid\mathbf x)")
        st.latex(r"h(t\mid\mathbf x_i)=h_0(t)e^{\boldsymbol\beta^\top\mathbf x_i},\;\; \ell(\boldsymbol\beta)=\sum_{i:\delta_i=1}\Big[\boldsymbol\beta^\top\mathbf x_i-\ln\!\!\sum_{j\in\mathcal R(t_i)}\!e^{\boldsymbol\beta^\top\mathbf x_j}\Big]")
        st.latex(r"\mathcal L_{\text{DeepSurv}}(\theta)=-\tfrac{1}{N_{\delta=1}}\sum_{i:\delta_i=1}\Big(g_\theta(\mathbf x_i)-\ln\!\!\sum_{j\in\mathcal R(t_i)}\!e^{g_\theta(\mathbf x_j)}\Big)+\lambda\|\theta\|_2^2")
        st.latex(r"\ln T_i=\mu+f_\theta(\mathbf x_i)+\sigma\epsilon_i\quad\text{(XGBoost AFT)}")
        st.latex(r"\mathrm{Trigger}_i(t)=\mathbb I\big(\hat S(t\mid\mathbf x_i)<\tau_{seg}\big)\land\mathbb I\big(\partial_t\hat h(t\mid\mathbf x_i)>0\big)")
        st.latex(r"\Delta\hat S_i\cdot\widehat{pLTV}_i>C_{inc}(a_i)+\hat S(t\mid\mathbf x_i)\,C_{cann}(a_i)")
        st.latex(r"\Delta\mathbb E[T_i\mid a_i]=\int_0^{T_{max}}\!\big(\hat S(u\mid\mathbf x_i,do(a_i))-\hat S(u\mid\mathbf x_i,do(0))\big)du")
        st.latex(r"\mathrm{IBS}=\tfrac1{t_{max}}\!\int_0^{t_{max}}\!\mathrm{BS}(t)\,dt")

# ------------------------------------------------------------------------------------------ Tab 2
with t2:
    ds = load_df("dataset.parquet", "data")
    st.subheader("Kaplan-Meier survival by cohort")
    strat = st.selectbox("Stratify by", ["Vertical (Hotel vs Retail)", "IPT ratio", "Loyalty point dormancy", "Support sentiment"])
    if strat.startswith("Vertical"):
        grp = ds["vertical"]
    elif strat == "IPT ratio":
        grp = pd.qcut(ds["ipt_ratio"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    elif strat.startswith("Loyalty"):
        grp = pd.qcut(ds["points_redemption_dormancy_days"], 4, labels=["Q1 active", "Q2", "Q3", "Q4 dormant"])
    else:
        grp = pd.cut(ds["post_stay_support_sentiment"], [-1.01, -.2, .2, 1.01], labels=["negative", "neutral", "positive"])
    fig = go.Figure()
    for gname in pd.Series(grp).dropna().unique().tolist():
        m = (grp == gname).to_numpy()
        km = KaplanMeierFitter().fit(ds.duration[m], ds.event[m])
        sf = km.survival_function_
        ci = km.confidence_interval_
        fig.add_trace(go.Scatter(x=sf.index, y=sf.iloc[:, 0], mode="lines", name=f"{gname} (n={m.sum():,})", line_shape="hv"))
        fig.add_trace(go.Scatter(x=list(ci.index) + list(ci.index[::-1]), y=list(ci.iloc[:, 0]) + list(ci.iloc[:, 1][::-1]),
                                 fill="toself", opacity=.12, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_hline(y=0.65, line_dash="dash", annotation_text="tau_seg = 0.65")
    fig.update_layout(**PX, xaxis_title="Days", yaxis_title="S(t)", yaxis_range=[0, 1.02])
    st.plotly_chart(fig, width="stretch")
    l, r = st.columns(2)
    with l:
        st.subheader("Cox hazard ratios (per 1 SD)")
        hr = load_df("cox_hazard_ratios.csv").sort_values("hazard_ratio")
        f2 = go.Figure(go.Scatter(x=hr.hazard_ratio, y=[DISPLAY.get(x, x) for x in hr.feature], mode="markers",
                                  error_x=dict(type="data", symmetric=False, array=hr.hr_upper_95 - hr.hazard_ratio,
                                               arrayminus=hr.hazard_ratio - hr.hr_lower_95)))
        f2.add_vline(x=1, line_dash="dash")
        f2.update_layout(**PX, xaxis_type="log", xaxis_title="Hazard ratio exp(beta) with 95% CI")
        st.plotly_chart(f2, width="stretch")
    with r:
        st.subheader("Feature velocity distribution")
        feat = st.selectbox("Feature", ["ipt_ratio", "email_open_velocity_ratio", "points_redemption_dormancy_days",
                                        "ipt_acceleration", "app_session_slope_14d"])
        lo, hi = ds[feat].quantile([.01, .99])
        f3 = go.Figure()
        for ev, nm in [(1, "churned"), (0, "censored")]:
            f3.add_trace(go.Histogram(x=ds.loc[ds.event == ev, feat].clip(lo, hi), name=nm, opacity=.6, histnorm="probability density"))
        f3.update_layout(**PX, barmode="overlay", xaxis_title=DISPLAY.get(feat, feat))
        st.plotly_chart(f3, width="stretch")

# ------------------------------------------------------------------------------------------ Tab 3
with t3:
    rows = pd.DataFrame([{k: v for k, v in r.items() if k not in ("auc_curve", "auc_t", "brier_t")} for r in metrics["models"]])
    st.subheader("Side-by-side comparison (held-out test set)")
    show = rows.rename(columns={"c_index_uno": "Uno C", "c_index_harrell": "Harrell C", "auc_mean": "Mean AUC(t)", "ibs": "IBS",
                                "latency_ms_per_1k": "Latency ms/1k rows", "train_seconds": "Train s", "device": "Device"})
    st.dataframe(show.style.format({c: "{:.4f}" for c in ["Uno C", "Harrell C", "Mean AUC(t)", "IBS"]} | {"Latency ms/1k rows": "{:.1f}", "Train s": "{:.1f}"})
                 .highlight_max(subset=["Uno C", "Mean AUC(t)"], color="#cfe8d5").highlight_min(subset=["IBS"], color="#cfe8d5"),
                 width="stretch", hide_index=True)
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Uno C-index (higher better)", "IBS (lower better)", "Latency ms / 1k rows"))
    for i, c in enumerate(["c_index_uno", "ibs", "latency_ms_per_1k"], 1):
        fig.add_trace(go.Bar(x=rows.model, y=rows[c], showlegend=False), row=1, col=i)
    fig.update_layout(**PX)
    st.plotly_chart(fig, width="stretch")
    l, r = st.columns(2)
    with l:
        f2 = go.Figure()
        for mr in metrics["models"]:
            cur = mr["auc_curve"]
            f2.add_trace(go.Scatter(x=cur["t"], y=cur["auc"], name=mr["model"], mode="lines"))
        f2.update_layout(**PX, title="Time-dependent AUC(t)", xaxis_title="Days", yaxis_title="AUC")
        st.plotly_chart(f2, width="stretch")
    with r:
        st.markdown("**Calibration @ 90 days (predicted vs Kaplan-Meier observed)**")
        img = OUT / "plots" / "calibration_90d.png"
        if img.exists():
            st.image(str(img))
    st.caption(f"Ensemble weights: { {k: round(v, 3) for k, v in metrics['ensemble']['weights'].items()} }, calibration gamma={metrics['ensemble']['gamma']:.2f}")

# ------------------------------------------------------------------------------------------ Tab 4
with t4:
    st.subheader("Customer survival simulator & AI retention concierge")
    l, r = st.columns([1, 2])
    with l:
        vertical = st.radio("Vertical", ["hotel_loyalty", "subscription_retail"], horizontal=True)
        ipt = st.slider("IPT ratio (days since last / mean IPT)", 0.2, 5.0, 2.2, 0.1)
        acc = st.slider("IPT acceleration (days)", -10.0, 40.0, 10.0, 1.0)
        email_drop = st.slider("Email-open velocity drop (%)", 0, 95, 60)
        dorm = st.slider("Points dormancy (days)", 0, 400, 120)
        pltv = st.slider("Predicted LTV net margin ($)", 20, 2500, 600, 10)
        unresolved = st.checkbox("Unresolved support ticket", True)
        ticket = st.text_area("Support ticket text", "The room was dirty and nobody resolved my complaint. Very frustrated.")
    rec = {"vertical": vertical, "ipt_ratio": ipt, "ipt_acceleration": acc, "email_open_velocity_ratio": 1 - email_drop / 100,
           "points_redemption_dormancy_days": dorm, "ticket_text": ticket, "unresolved_ticket_flag": int(unresolved),
           "predicted_ltv_net_margin": float(pltv)}
    pred, dec = svc.predict([rec])[0], svc.recommend([rec])[0]
    with r:
        st.markdown(f"### Quadrant: :{ {'PROACTIVE_SAVE': 'green', 'SURE_THING': 'blue', 'WATCHLIST': 'orange', 'LOST_CAUSE': 'red'}[dec['quadrant']] }-badge[{dec['quadrant']}]")
        c = st.columns(4)
        c[0].metric("S(30d)", f"{dec['survival_at_decision_day']:.1%}")
        c[1].metric("Offer", dec["recommended_offer"])
        c[2].metric("Tenure lift", f"{dec['expected_tenure_lift_days']:.1f} d")
        c[3].metric("Net margin delta", f"${dec['net_margin_delta']:.2f}")
        X, _ = svc.featurize([rec])
        grid = np.arange(1, 181.0)
        S = svc.model.predict_survival_function(X, grid)[0]
        H = svc.model.predict_hazard(X, grid)[0]
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Survival S(t|x)", "Hazard h(t|x)"))
        fig.add_trace(go.Scatter(x=grid, y=S, name="S(t)", line=dict(color=QCOLOR[dec["quadrant"]])), row=1, col=1)
        fig.add_hline(y=0.65, line_dash="dash", row=1, col=1); fig.add_hline(y=0.80, line_dash="dot", row=1, col=1)
        fig.add_trace(go.Scatter(x=grid, y=H, name="h(t)", line=dict(color="#8e44ad")), row=1, col=2)
        fig.update_layout(**PX, showlegend=False)
        fig.update_yaxes(range=[0, 1.02], row=1, col=1)
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"**Next action:** {dec['next_action']}  \n**Top drivers:** {', '.join(dec['top_drivers']) or 'none material'}")
        st.markdown("**Retention copy** " + (":green-badge[local LLM]" if dec["copy_source"] == "llm" else ":orange-badge[deterministic fallback]"))
        st.success(dec["outreach_copy"])

# ------------------------------------------------------------------------------------------ Tab 5
with t5:
    st.subheader("Policy guardrail & budget optimizer")
    c1, c2, c3 = st.columns(3)
    tau = c1.slider("tau_seg (survival trigger threshold)", 0.2, 0.9, 0.65, 0.01)
    use_budget = c2.checkbox("Apply budget cap", False)
    budget = c3.number_input("Budget ($)", 0, 200000, 20000, 1000, disabled=not use_budget)
    res = svc.simulate(tau, float(budget) if use_budget else None)
    s, n_ = res["survival_policy"], res["naive_policy"]
    k = st.columns(4)
    k[0].metric("Targeted (survival)", f"{s['n_treated']:,}", f"naive {n_['n_treated']:,}", delta_color="off")
    k[1].metric("Promo spend", f"${s['spend']:,.0f}", f"{res['promo_spend_saved_pct']:.1f}% vs naive", delta_color="inverse")
    k[2].metric("Realised net margin", f"${s['net_margin']:,.0f}", f"naive ${n_['net_margin']:,.0f}", delta_color="off")
    k[3].metric("Tenure lift (targeted)", f"{s['tenure_lift_pct_targeted']:.1f}%", f"naive {n_['tenure_lift_pct_targeted']:.1f}%", delta_color="off")
    fr = load_df("pareto_frontier.csv")
    fig = go.Figure()
    for pol, g in fr.groupby("policy"):
        fig.add_trace(go.Scatter(x=g.spend, y=g.net_margin, mode="lines+markers", name=pol,
                                 text=[f"threshold {t:.2f}" for t in g.threshold], hovertemplate="%{text}<br>spend $%{x:,.0f}<br>net margin $%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=[s["spend"]], y=[s["net_margin"]], mode="markers", name="Current setting",
                             marker=dict(size=14, symbol="star", color="#e67e22")))
    fig.update_layout(**PX, title="Pareto frontier: promo spend vs realised net margin", xaxis_title="Promo spend ($)", yaxis_title="Realised net margin ($)")
    st.plotly_chart(fig, width="stretch")
    qc = pd.Series(res["quadrant_counts"])
    st.plotly_chart(go.Figure(go.Bar(x=qc.index, y=qc.values, marker_color=[QCOLOR[q] for q in qc.index])).update_layout(**PX, title="Lifecycle quadrants"),
                    width="stretch")
    Xs, raw = svc._sim_data()
    d = decide(svc.model, Xs, raw["predicted_ltv_net_margin"].to_numpy(float), GuardrailConfig.from_config(tau_seg=tau))
    camp = pd.concat([raw[["customer_id", "vertical", "predicted_ltv_net_margin"]], d], axis=1)
    camp = camp[camp.quadrant == "PROACTIVE_SAVE"].sort_values("net_margin_delta", ascending=False)
    if use_budget:
        camp = camp[(camp.incentive_cost + camp.cannibalization_cost).cumsum() <= budget]
    st.download_button("Download campaign export (CSV)", camp.to_csv(index=False).encode(), "campaign_export.csv", "text/csv")
    st.dataframe(camp.head(200), width="stretch", hide_index=True)
