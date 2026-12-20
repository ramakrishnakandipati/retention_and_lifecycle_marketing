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
t1, t2, t3, t4, t5, t6 = st.tabs(["1 Overview & Methodology", "2 Cohort Exploration", "3 Model Benchmark",
                                  "4 Survival Simulator & Concierge", "5 Policy & Budget Optimizer", "6 End-to-End Flow"])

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


# ------------------------------------------------------------------------------------------ Tab 6
@st.cache_data(show_spinner="Running customers through the pipeline...")
def flow_cases() -> list[dict]:
    """Real held-out customers (one per vertical x quadrant) with their full stage-by-stage trace."""
    cases = []
    for rec in svc.flow_examples():
        cases.append({"rec": rec, "trace": svc.trace(rec)})
    return cases


def _fmt_money(x: float) -> str:
    return f"${x:,.2f}"


with t6:
    st.subheader("End-to-end flow: raw signals -> features -> survival models -> guardrails -> action")
    st.caption("Each case is a real customer from the held-out test set (four per vertical, one per lifecycle quadrant). "
               "Every stage shows the quality metric of that stage next to this customer's result.")
    cases = flow_cases()
    models_by = {r["model"]: r for r in metrics["models"]}
    vsel = st.radio("Vertical", ["hotel_loyalty", "subscription_retail"], horizontal=True, key="flow_vertical")
    pool = [c for c in cases if c["rec"]["vertical"] == vsel]
    labels = [f"{c['rec']['expected_quadrant']} - customer {c['rec']['customer_id']}" for c in pool]
    pick = st.selectbox("Example customer", labels, key="flow_example")
    case = pool[labels.index(pick)]
    rec, tr = case["rec"], case["trace"]
    dec = tr["decision"]
    q = dec["quadrant"]
    qcol = QCOLOR[q]
    sp, npol = sim.get("survival_policy", {}), sim.get("naive_policy", {})
    qshare = sim["quadrant_counts"][q] / max(sim["n"], 1) * 100

    # ---- flow diagram with this customer's value and the stage metric on every node --------------
    st.graphviz_chart(f"""digraph F {{ rankdir=LR; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=11, fillcolor="#eef3fa"];
      A [label="1 Ingest\\n{rec['vertical']}\\nN={metrics['n_episodes']:,} | censored {metrics['censoring_rate']:.0%}"];
      B [label="2 Features\\nIPT ratio {rec['ipt_ratio']:.2f}\\nCox Uno C {models_by['cox_ph']['c_index_uno']:.3f}"];
      C [label="3 Survival models\\nS(30)={tr['S_decision']:.1%}\\nbest {metrics['best_model']}: C {best['c_index_uno']:.3f} | IBS {best['ibs']:.3f}"];
      D [label="4 Guardrails\\ntrigger {'ON' if q == 'PROACTIVE_SAVE' else 'OFF'}\\n{q}\\n({qshare:.0f}% of portfolio)", fillcolor="{qcol}", fontcolor="white"];
      E [label="5 Action\\n{dec['recommended_offer']}\\nnet {_fmt_money(dec['net_margin_delta'])}"];
      F [label="6 Portfolio KPIs\\ntenure lift {sim.get('tenure_lift_pct', 0):.1f}%\\nspend saved {sim.get('promo_spend_saved_pct', 0):.0f}%", fillcolor="#fdf1d8"];
      A->B->C->D->E->F; }}""")

    # ---- stage 1 --------------------------------------------------------------------------------
    st.markdown("### Stage 1 - Ingest raw signals")
    c = st.columns(4)
    c[0].metric("Episodes in training set", f"{metrics['n_episodes']:,}")
    c[1].metric("Right-censored", f"{metrics['censoring_rate']:.1%}")
    c[2].metric("Customer pLTV (net margin)", _fmt_money(rec["predicted_ltv_net_margin"]))
    c[3].metric("Observed outcome (untreated)", f"{'churned' if rec['observed_event'] else 'censored'} @ {rec['observed_duration']:.0f} d")
    st.markdown(f"Customer `{rec['customer_id']}` - tier {int(rec['loyalty_tier'])}, tenure {rec['tenure_months']:.0f} months. "
                f"Latest support ticket: *\"{rec['ticket_text'] or 'none'}\"*")

    # ---- stage 2 --------------------------------------------------------------------------------
    st.markdown("### Stage 2 - Velocity features & sentiment")
    ft = pd.DataFrame(tr["features"])
    ft["signal"] = np.where(ft.risk_contrib > 0.05, "raises churn risk", np.where(ft.risk_contrib < -0.05, "lowers churn risk", "neutral"))
    ft = ft.rename(columns={"feature": "Feature", "value": "Value", "z": "z-score vs training", "risk_contrib": "Cox log-hazard contribution"})
    l, r = st.columns([3, 2])
    with l:
        st.dataframe(ft.style.format({"Value": "{:.2f}", "z-score vs training": "{:+.2f}", "Cox log-hazard contribution": "{:+.3f}"}), width="stretch", hide_index=True)
    with r:
        cc = ft["Cox log-hazard contribution"]
        figz = go.Figure(go.Bar(x=cc, y=ft["Feature"], orientation="h",
                                marker_color=["#c0392b" if v > 0.05 else "#2e9e5b" if v < -0.05 else "#9aa5b1" for v in cc]))
        figz.update_layout(**{**PX, "height": 330}, title="Drivers: Cox log-hazard contribution (red = raises risk)", xaxis_title="beta x z")
        st.plotly_chart(figz, width="stretch")
    sent = next(f["value"] for f in tr["features"] if "sentiment" in f["feature"].lower())
    c = st.columns(3)
    c[0].metric("Ticket sentiment", f"{sent:+.2f}", help="-1 very negative ... +1 very positive")
    c[1].metric("Sentiment source", "local LLM" if tr["sentiment_source"] == "llm" else "lexicon fallback")
    c[2].metric("Cox Uno C (feature-set strength)", f"{models_by['cox_ph']['c_index_uno']:.3f}")

    # ---- stage 3 --------------------------------------------------------------------------------
    st.markdown("### Stage 3 - Survival models (six model families + ensemble)")
    pm = pd.DataFrame(tr["per_model"]).set_index("model")
    perf = pd.DataFrame(models_by).T[["c_index_uno", "ibs", "auc_mean"]].astype(float)
    tab = pm.join(perf).rename(columns={"S7": "S(7d)", "S30": "S(30d)", "S90": "S(90d)", "S180": "S(180d)", "c_index_uno": "Uno C (test)",
                                        "ibs": "IBS (test)", "auc_mean": "Mean AUC(t)"})
    st.dataframe(tab.style.format("{:.3f}").background_gradient(subset=["S(30d)"], cmap="RdYlGn", vmin=0, vmax=1), width="stretch")
    c = st.columns(4)
    c[0].metric("Ensemble/best S(30d)", f"{tr['S_decision']:.1%}")
    c[1].metric("Model agreement (S30 spread)", f"{tr['model_spread_S30']:.3f}", help="max - min S(30d) across the six models; small = consensus")
    c[2].metric("Risk percentile", f"{tr['risk_percentile']:.0f}th", help="vs. training risk scores; higher = riskier")
    c[3].metric("Hazard slope dh/dt @30d", f"{tr['hazard_slope']:+.5f}")
    g = np.array(tr["grid"])
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Survival S(t|x)", "Hazard h(t|x)"))
    fig.add_trace(go.Scatter(x=g, y=tr["S"], name="S(t)", line=dict(color=qcol)), row=1, col=1)
    fig.add_hline(y=tr["trigger"]["tau_seg"], line_dash="dash", annotation_text="tau_seg", row=1, col=1)
    fig.add_vline(x=30, line_dash="dot", row=1, col=1)
    fig.add_trace(go.Scatter(x=g, y=tr["h"], name="h(t)", line=dict(color="#8e44ad")), row=1, col=2)
    fig.update_layout(**PX, showlegend=False)
    st.plotly_chart(fig, width="stretch")

    # ---- stage 4 --------------------------------------------------------------------------------
    st.markdown("### Stage 4 - Guardrail engine")
    t_ = tr["trigger"]
    c = st.columns(4)
    c[0].metric(f"S(30d) < tau ({t_['tau_seg']})", "YES" if t_["S_below_tau"] else "NO")
    c[1].metric("Hazard rising", "YES" if t_["hazard_rising"] else "NO")
    c[2].metric("Sure-thing (S >= 0.80)", "YES" if tr["S_decision"] >= t_["sure_thing"] else "NO")
    c[3].metric("Lost-cause (S < 0.25)", "YES" if tr["S_decision"] < t_["lost_cause"] else "NO")
    ot = pd.DataFrame(tr["offers"])
    ot["passes"] = np.where(ot["passes"], "PASS", "blocked")
    ot = ot.rename(columns={"offer": "Offer", "delta_S90": "dS(90d)", "gross_value": "dS x pLTV", "cost": "Incentive cost",
                            "cannibalisation": "S x cannibalisation", "net_margin": "Net margin", "passes": "Margin guardrail"})
    st.dataframe(ot.style.format({"dS(90d)": "{:.3f}", "dS x pLTV": "${:,.2f}", "Incentive cost": "${:,.2f}", "S x cannibalisation": "${:,.2f}",
                                  "Net margin": "${:,.2f}"}), width="stretch", hide_index=True)
    st.markdown(f"**Decision:** :{ {'PROACTIVE_SAVE': 'green', 'SURE_THING': 'blue', 'WATCHLIST': 'orange', 'LOST_CAUSE': 'red'}[q] }-badge[{q}] "
                f"- {dec['next_action']}")
    qc = pd.Series(sim["quadrant_counts"])
    st.caption("Portfolio quadrant mix (held-out test set): " + ", ".join(f"{k} {v / sim['n']:.0%}" for k, v in qc.items())
               + f". This customer sits in the {qshare:.0f}% {q} segment.")

    # ---- stage 5 --------------------------------------------------------------------------------
    st.markdown("### Stage 5 - Action & concierge copy")
    c = st.columns(4)
    c[0].metric("Offer", dec["recommended_offer"])
    c[1].metric("Expected tenure lift", f"{dec['expected_tenure_lift_days']:.1f} d")
    c[2].metric("Net margin delta", _fmt_money(dec["net_margin_delta"]))
    c[3].metric("Incentive cost", _fmt_money(dec["incentive_cost"]))
    if tr["S_treated"] is not None:
        fa = go.Figure()
        fa.add_trace(go.Scatter(x=g, y=tr["S"], name="No action", line=dict(color="#7f8c8d")))
        fa.add_trace(go.Scatter(x=g, y=tr["S_treated"], name=f"With {dec['recommended_offer']}", line=dict(color="#2e9e5b"),
                                fill="tonexty", fillcolor="rgba(46,158,91,0.15)"))
        fa.update_layout(**{**PX, "height": 320}, title="Counterfactual survival: shaded area = expected tenure gain", xaxis_title="Days", yaxis_title="S(t)")
        st.plotly_chart(fa, width="stretch")
    st.markdown("**Retention copy** " + (":green-badge[local LLM]" if dec["copy_source"] == "llm" else ":orange-badge[deterministic fallback]"))
    st.success(dec["outreach_copy"])
    st.caption("Top drivers: " + (", ".join(dec["top_drivers"]) or "none material"))

    # ---- stage 6: overall ------------------------------------------------------------------------
    st.markdown("### Stage 6 - Overall metrics")
    c = st.columns(5)
    c[0].metric("Uno C-index", f"{best['c_index_uno']:.3f}")
    c[1].metric("IBS", f"{best['ibs']:.3f}")
    c[2].metric("Tenure lift (targeted)", f"{sp.get('tenure_lift_pct_targeted', 0):.1f}%", f"naive {npol.get('tenure_lift_pct_targeted', 0):.1f}%", delta_color="off")
    c[3].metric("Promo spend", f"${sp.get('spend', 0):,.0f}", f"{sim.get('promo_spend_saved_pct', 0):.1f}% vs naive", delta_color="inverse")
    c[4].metric("Realised net margin", f"${sp.get('net_margin', 0):,.0f}", f"naive ${npol.get('net_margin', 0):,.0f}", delta_color="off")
    st.markdown("**All eight example customers through the same flow**")
    allrows = []
    for cs in cases:
        rr, tt = cs["rec"], cs["trace"]
        allrows.append({"Vertical": rr["vertical"], "Customer": rr["customer_id"], "pLTV $": rr["predicted_ltv_net_margin"],
                        "Sentiment": next(f["value"] for f in tt["features"] if "sentiment" in f["feature"].lower()),
                        "S(30d)": tt["S_decision"], "Risk pctile": tt["risk_percentile"], "Model spread": tt["model_spread_S30"],
                        "Quadrant": tt["decision"]["quadrant"], "Offer": tt["decision"]["recommended_offer"],
                        "Tenure lift d": tt["decision"]["expected_tenure_lift_days"], "Net margin $": tt["decision"]["net_margin_delta"],
                        "Observed (untreated)": f"{'churned' if rr['observed_event'] else 'censored'} @ {rr['observed_duration']:.0f}d"})
    st.dataframe(pd.DataFrame(allrows).style.format({"pLTV $": "{:,.0f}", "Sentiment": "{:+.2f}", "S(30d)": "{:.3f}", "Risk pctile": "{:.0f}",
                                                     "Model spread": "{:.3f}", "Tenure lift d": "{:.1f}", "Net margin $": "{:,.2f}"}),
                 width="stretch", hide_index=True)
