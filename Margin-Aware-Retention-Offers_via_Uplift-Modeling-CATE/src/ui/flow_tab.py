"""Tab 6 - end-to-end flow: every pipeline stage with a flow diagram, live metrics and >= 2 worked examples.

Three real customers from the RCT test cohort are followed through the whole pipeline
(A = Persuadable who gets an offer, B = Sure Thing who is suppressed, C = Sleeping Dog who is suppressed),
so the examples connect stage to stage. All numbers are read from the artifacts in ``outputs/``.
Ground-truth values are shown only as labelled "synthetic ground truth" for verification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.feature_engineering import FEATURES, load_modeling_frame
from src.evaluation import uplift_metrics as um
from src.policy import guardrails as gr
from src.policy.llm_copywriter import critique_copy, generate_copy, regex_audit, template_copy
from src.utils.config import output_dir

STAGE_COLORS = ["#2a6fdb", "#7a5cc7", "#e08a1e", "#2a9d6f", "#c8413b", "#4a5568"]


def money(x, d=0):
    return f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}"


def dot(nodes: list[tuple[str, str]], color: str, extra_edges: list[tuple[int, int, str]] | None = None) -> str:
    """Left-to-right flow with metric text inside each node. nodes = [(title, metrics_text)]."""
    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,'
             f' fillcolor="white", color="{color}", penwidth=1.6, margin="0.18,0.10"]; edge [color="#6b7280", arrowsize=0.8];']
    esc = lambda x: x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for i, (t, m) in enumerate(nodes):
        label = f"<<B>{esc(t)}</B><BR/><FONT POINT-SIZE='10' COLOR='#374151'>{esc(m).replace(chr(10), '<BR/>')}</FONT>>"
        lines.append(f"n{i} [label={label}];")
    for i in range(len(nodes) - 1):
        lines.append(f"n{i} -> n{i + 1};")
    for a, b, lab in extra_edges or []:
        lines.append(f'n{a} -> n{b} [label="{lab}", style=dashed, fontsize=9];')
    lines.append("}")
    return "\n".join(lines)


@st.cache_data(show_spinner=False)
def _frames():
    raw = pd.read_parquet(output_dir("data") / "raw_customers.parquet")
    truth = pd.read_parquet(output_dir("data") / "ground_truth.parquet")
    feats = load_modeling_frame()
    return raw, truth, feats


def _pick(df: pd.DataFrame, mask: pd.Series, q: float = 0.5) -> pd.Series:
    sub = df[mask].sort_values("tau_r_hat")
    return sub.iloc[int(len(sub) * q)]


def render(S, te: pd.DataFrame, preds: pd.DataFrame, metrics: dict, CFG: dict) -> None:
    raw, truth, feats = _frames()
    best = metrics["best_model"]
    bm = metrics["models"][best]["test"]
    pol = pd.DataFrame(bm["policies"]).set_index("policy")
    star, blanket = pol.loc[um.POLICY_NAMES[4]], pol.loc[um.POLICY_NAMES[1]]
    disc = CFG["economics"]["default_discount"]
    g = gr.GuardrailConfig.from_config(CFG)

    # ---- decisions for the whole RCT test cohort with the deployed model
    t = te.merge(truth, on="customer_id")
    t["tau_r_hat"] = preds[f"{best}__tau"].values
    t["tau_std"] = preds[f"{best}__tau_std"].values
    t["p0_hat"] = S.population_scores().loc[t.customer_id, "p0"].values
    dec = gr.apply_guardrails(t.customer_id, t.tau_r_hat, t.tau_std, t.p0_hat, t.margin_per_renewal, t.gross_basket_revenue, disc, g)
    t = t.join(dec.drop(columns=["customer_id", "p0", "tau_r", "margin_per_renewal"]).set_index(t.index), rsuffix="_dec")
    # three tracked customers (deterministic picks)
    A = _pick(t, (t.archetype == "persuadable") & (t.action == "SEND_OFFER"))
    B = _pick(t, (t.archetype == "sure_thing") & (t.action == "SUPPRESS"))
    C = _pick(t, (t.archetype == "sleeping_dog") & (t.action == "SUPPRESS"))
    border = t[(t.flag_positive_cate) & (~t.flag_lcb_ok)]
    D = border.sort_values("tau_margin").iloc[len(border) // 2] if len(border) else None
    names = {A.customer_id: "A · Persuadable", B.customer_id: "B · Sure Thing", C.customer_id: "C · Sleeping Dog"}

    # =================================================================== overall
    st.subheader("Overall pipeline result")
    st.caption(f"Held-out randomized (RCT) test cohort, n = {metrics['n_test']:,}, historical {disc:.0%} discount. "
               "Every number on this tab is read live from `outputs/` artifacts.")
    k = st.columns(6)
    k[0].metric("Best model", best, f"selected on RCT-val")
    k[1].metric("π* net-margin lift", f"{money(star.dr_lift_per_customer, 2)}/cust", f"CI {star.lift_ci_lo:.2f} … {star.lift_ci_hi:.2f}")
    k[2].metric("Blanket discount lift", f"{money(blanket.dr_lift_per_customer, 2)}/cust", f"{money(blanket.dr_total_lift)} total", delta_color="off")
    k[3].metric("Customers offered", f"{star.treat_rate:.1%}", f"vs 100% blanket", delta_color="off")
    k[4].metric("Campaign ROI π*", f"{star.roi:.2f}x", f"blanket {blanket.roi:.2f}x", delta_color="off")
    k[5].metric("Cannibalized margin saved", money(blanket.cannibalized_margin - star.cannibalized_margin),
                f"{(1 - star.cannibalized_margin / blanket.cannibalized_margin):.0%} less", delta_color="off")

    funnel_n = len(t)
    stages = [("Customers scored", funnel_n),
              ("τ_margin > 0", int(t.flag_positive_cate.sum())),
              ("+ LCB > τ_min", int((t.flag_positive_cate & t.flag_lcb_ok).sum())),
              ("+ margin floor ok", int(t.is_eligible.sum())),
              ("+ not ghost holdout → SEND", int((t.action == "SEND_OFFER").sum()))]
    ff = go.Figure(go.Funnel(y=[s for s, _ in stages], x=[n for _, n in stages], textinfo="value+percent initial",
                             marker=dict(color=STAGE_COLORS[:5])))
    ff.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(ff, width="stretch")
    c2.markdown("**Tracked customers (same three flow through every stage)**")
    c2.dataframe(pd.DataFrame([{"Tag": names[x.customer_id], "ID": x.customer_id, "Decision": x.action,
                                "τ_margin $": round(x.tau_margin, 2)} for x in (A, B, C)]), hide_index=True, width="stretch")
    st.markdown("---")

    # =================================================================== stage 1
    st.markdown("### Stage 1 · Data generation & feature engineering")
    n_all = len(raw)
    naive = None
    obs = raw.merge(truth, on="customer_id")
    o = obs[obs.is_rct == 0]
    naive = o[o.treatment == 1].renewed.mean() - o[o.treatment == 0].renewed.mean()
    true_ate = o.tau_r_true.mean()
    mix = truth.archetype.value_counts(normalize=True)
    st.graphviz_chart(dot([
        ("Synthetic generator", f"{n_all:,} customers\n4 archetypes"),
        ("Assignment", f"{raw.is_rct.mean():.0%} RCT (p=0.5)\n{1 - raw.is_rct.mean():.0%} historical rule"),
        ("Raw behaviour logs", "orders, revenue, COGS,\nemails, loyalty points"),
        ("Feature engineering", f"{len(FEATURES)} features\n+ M, G, C economics"),
        ("Splits", f"obs_train {int((feats.split == 'obs_train').sum()):,}\nobs_val {int((feats.split == 'obs_val').sum()):,}\nrct_val {int((feats.split == 'rct_val').sum()):,} · rct_test {int((feats.split == 'rct_test').sum()):,}"),
    ], STAGE_COLORS[0]))
    m = st.columns(5)
    m[0].metric("Archetype mix %", "/".join(f"{mix[a] * 100:.0f}" for a in ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]), "Pers/Sure/Lost/Dogs", delta_color="off")
    m[1].metric("Naive observed effect", f"{naive:+.1%}", "wrong sign: confounded", delta_color="off")
    m[2].metric("True average effect (synthetic)", f"{true_ate:+.1%}")
    m[3].metric("Treated share (historical rule)", f"{o.treatment.mean():.1%}")
    m[4].metric("RCT covariate balance max |SMD|", f"{pd.read_csv(output_dir('feature_viz') / 'covariate_balance.csv').query('cohort == \"RCT\"').smd.abs().max():.3f}")
    st.markdown("**Worked examples - raw log → engineered feature**")
    ex = []
    for who in (A, B):
        r = raw[raw.customer_id == who.customer_id].iloc[0]
        f = feats[feats.customer_id == who.customer_id].iloc[0]
        ex.append({"Customer": names[who.customer_id],
                   "revenue_12m / orders_12m → basket": f"{r.revenue_12m:,.0f} / {r.orders_12m} → ${f.avg_basket_gross_revenue:,.1f}",
                   "(rev − COGS)/rev → gross margin": f"{f.trailing_12m_gross_margin_pct:.1%}",
                   "promo Δqty / Δprice → elasticity": f"{r.promo_qty_change_pct:.2f} / {r.promo_price_change_pct:.2f} → {f.price_elasticity_idx:.2f}",
                   "opens_8w / 8 → open velocity": f"{r.emails_opened_8w} / 8 → {f.campaign_open_velocity:.2f}",
                   "visits+3·complaints → unsub risk": f"{r.unsub_page_visits_90d}+3·{r.spam_complaints_90d} → {f.unsubscribe_risk_score:.2f}",
                   "M = basket × margin": money(f.margin_per_renewal, 2), "C = 20% × basket": money(disc * f.gross_basket_revenue, 2)})
    st.dataframe(pd.DataFrame(ex).set_index("Customer").T, width="stretch")
    st.markdown("---")

    # =================================================================== stage 2
    st.markdown("### Stage 2 · Causal model training (GPU)")
    mm = metrics["models"]
    st.graphviz_chart(dot([
        ("Nuisance models", "P0 baseline, μ0/μ1\nXGBoost CUDA"),
        ("DragonNet / TARNet", f"PyTorch CUDA bf16\n{mm['DragonNet']['train_seconds']:.0f}s / {mm['TARNet']['train_seconds']:.0f}s"),
        ("X- / DR-Learner", f"XGB CUDA + bootstrap\n{mm['X-Learner']['train_seconds']:.0f}s / {mm['DR-Learner']['train_seconds']:.0f}s"),
        ("CausalForestDML", f"XGB CUDA nuisances\n{mm['CausalForestDML']['train_seconds']:.0f}s"),
        ("Select best", f"RCT-val π* value\n→ {best}"),
    ], STAGE_COLORS[1]))
    rows = [{"Model": n + (" ⭐" if n == best else ""), "Train s": v["train_seconds"], "corr(τ̂_R, truth)": v["test"]["tau_r_corr_truth"],
             "RMSE τ_R": v["test"]["tau_r_rmse_truth"], "95% CI coverage": v["test"]["ci95_coverage_tau_r"],
             "RCT-val π* lift": v["val"]["policy_pi_star"]["dr_lift_per_customer"]} for n, v in mm.items()]
    st.dataframe(pd.DataFrame(rows).style.format({"Train s": "{:.0f}", "corr(τ̂_R, truth)": "{:.3f}", "RMSE τ_R": "{:.3f}",
                                                  "95% CI coverage": "{:.0%}", "RCT-val π* lift": "{:.3f}"}), hide_index=True, width="stretch")
    st.markdown("**Worked examples - the five models' renewal-uplift estimate τ̂_R (± 1.96σ) vs synthetic truth**")
    ex = []
    for who in (A, C, B):
        row = {"Customer": names[who.customer_id], "Truth τ_R": f"{who.tau_r_true:+.3f}"}
        i = te.index[te.customer_id == who.customer_id][0]
        for mname in mm:
            tau, sd = preds[f"{mname}__tau"].iloc[i], preds[f"{mname}__tau_std"].iloc[i]
            row[mname] = f"{tau:+.3f} ± {1.96 * sd:.3f}"
        ex.append(row)
    st.dataframe(pd.DataFrame(ex), hide_index=True, width="stretch")
    st.caption("A is a strong responder (τ_R ≈ +0.3), C is harmed by the offer (τ_R < 0), B is indifferent (≈ 0) - the models rank them correctly.")
    st.markdown("---")

    # =================================================================== stage 3
    st.markdown("### Stage 3 · Evaluation on the randomized holdout")
    dt = um.decile_table(preds[f"{best}__tau_margin"].values, te.net_margin.values, te.treatment.values)
    st.graphviz_chart(dot([
        ("Score RCT test", f"n = {metrics['n_test']:,}\nτ_margin = τ_R(M−C) − P0·C"),
        ("Rank & curves", f"Qini {bm['qini_margin']:,.0f}\nAUUC {bm['auuc_margin']:,.0f}"),
        ("Decile calibration", f"top decile obs {dt.obs_uplift.iloc[0]:+.1f}$\nbottom {dt.obs_uplift.iloc[-1]:+.1f}$"),
        ("DR-OPE of 4 policies", f"π* {star.dr_lift_per_customer:+.2f}$/cust\nblanket {blanket.dr_lift_per_customer:+.2f}$/cust"),
    ], STAGE_COLORS[2]))
    pt = pol.reset_index()[["policy", "treat_rate", "dr_lift_per_customer", "lift_ci_lo", "lift_ci_hi", "roi", "cannibalized_margin"]]
    pt.columns = ["Policy", "Treated", "Lift $/cust", "CI lo", "CI hi", "ROI", "Cannibalized $"]
    st.dataframe(pt.style.format({"Treated": "{:.1%}", "Lift $/cust": "{:+.3f}", "CI lo": "{:+.3f}", "CI hi": "{:+.3f}", "ROI": "{:.2f}", "Cannibalized $": "{:,.0f}"}),
                 hide_index=True, width="stretch")
    st.markdown("**Worked examples - calibration at the two ends of the ranking (observed RCT uplift vs predicted)**")
    d1, d10 = dt.iloc[0], dt.iloc[-1]
    ec = st.columns(2)
    ec[0].success(f"**Decile 1 (highest predicted net lift)** · n={int(d1.n)}\n\npredicted {money(d1.pred_tau, 2)} vs observed "
                  f"{money(d1.obs_uplift, 2)} (±{1.96 * d1.obs_se:.2f}) per customer → *worth offering*")
    ec[1].error(f"**Decile 10 (lowest predicted net lift)** · n={int(d10.n)}\n\npredicted {money(d10.pred_tau, 2)} vs observed "
                f"{money(d10.obs_uplift, 2)} (±{1.96 * d10.obs_se:.2f}) per customer → *discount destroys margin*")
    st.markdown("---")

    # =================================================================== stage 4
    st.markdown("### Stage 4 · Guardrails & decision")
    st.graphviz_chart(dot([
        ("Quadrant", "τ_R, P0 thresholds"),
        ("τ_margin > 0", f"{stages[1][1]:,} pass"),
        ("LCB > τ_min", f"{stages[2][1]:,} pass\n(α = {g.lcb_alpha})"),
        ("Margin floor", f"(M−C) ≥ {g.margin_floor:.0%}·G\n{stages[3][1]:,} pass"),
        ("Ghost holdout", f"{g.ghost_holdout_pct:.0%} hash bucket\n{int(t.is_ghost_holdout.sum())} held out"),
        ("SEND_OFFER", f"{stages[4][1]:,} offers\n({stages[4][1] / funnel_n:.1%})"),
    ], STAGE_COLORS[3]))
    qtab = t.groupby("quadrant").agg(Customers=("customer_id", "size"), Offered=("action", lambda s: (s == "SEND_OFFER").sum()),
                                     Mean_tau_margin=("tau_margin", "mean")).reindex(gr.QUADRANTS)
    qtab["Offer rate"] = qtab.Offered / qtab.Customers
    st.dataframe(qtab.reset_index().rename(columns={"quadrant": "Quadrant", "Mean_tau_margin": "Mean τ_margin $"}).style.format(
        {"Mean τ_margin $": "{:+.2f}", "Offer rate": "{:.1%}"}), hide_index=True, width="stretch")
    st.markdown("**Worked examples - full decision trace**")
    cards = [(A, "✅"), (B, "⛔"), (C, "⛔")] + ([(D, "⚠️")] if D is not None else [])
    cols = st.columns(len(cards))
    for col, (x, icon) in zip(cols, cards):
        tag = names.get(x.customer_id, "D · Borderline (positive mean, wide CI)")
        col.markdown(f"**{icon} {tag}**  \n`{x.customer_id}` → **{x.action}**")
        col.markdown(f"- quadrant **{x.quadrant}**\n- P0 = {x.p0_hat:.2f}, τ_R = {x.tau_r_hat:+.3f}\n"
                     f"- τ_margin = {money(x.tau_margin, 2)} (LCB {money(x.tau_margin_lcb, 2)})\n"
                     f"- margin after discount = {x.post_discount_margin_pct:.0%} of basket\n- reasons: {x.reasons.replace('|', ' · ')}")
    st.markdown("---")

    # =================================================================== stage 5
    st.markdown("### Stage 5 · Offer copy & compliance (local Qwen3-VL)")
    probes = [("Enjoy 20% off your renewal", "discount", .2, True), ("Renew today and save 20%!", "discount", .2, True),
              ("Get 30% off now", "discount", .2, False), ("20% off plus 500 bonus points", "discount", .2, False),
              ("Enjoy 500 bonus loyalty points", "points", 500, True), ("Enjoy 900 bonus loyalty points", "points", 500, False),
              ("Take 15% off", "discount", .2, False)]
    hits = sum(regex_audit(tx, ot, v)["passed"] == exp for tx, ot, v, exp in probes)
    st.graphviz_chart(dot([
        ("Approved Persuadable", f"{int(((t.action == 'SEND_OFFER') & (t.quadrant == 'Persuadable')).sum()):,} eligible for copy"),
        ("LLM copywriter", "Qwen3-VL local\n(template fallback)"),
        ("Regex audit", "every % / points figure\n= approved offer"),
        ("LLM reviewer", "no extra benefits"),
        ("Ship or fall back", "non-compliant →\ntemplate"),
    ], STAGE_COLORS[4]))
    m = st.columns(3)
    m[0].metric("Regex-audit check set", f"{hits}/{len(probes)} correct", "labelled probe strings")
    m[1].metric("Copy only for", "approved Persuadables", f"{int((t.action == 'SEND_OFFER').sum()):,} candidates", delta_color="off")
    m[2].metric("Offline behaviour", "template fallback", "pipeline never fails", delta_color="off")
    st.markdown("**Worked examples - compliance audit (deterministic)**")
    ec = st.columns(2)
    good = template_copy({"favorite_category": A.favorite_category, "loyalty_tier": A.loyalty_tier}, "20% off")
    bad = f"Hi! Enjoy 30% off all {A.favorite_category} this week - our biggest discount ever!"
    for col, (label, txt) in zip(ec, (("✅ Approved copy for A", good), ("❌ Hallucinated copy (rejected)", bad))):
        a = critique_copy(txt, "discount", disc, use_llm=False)
        (col.success if a["passed"] else col.error)(f"**{label}**\n\n“{txt}”\n\naudit passed = **{a['passed']}** · issues: {a['issues'] or 'none'}")
    if st.button("Generate live copy for customer A with local LLM", key="flow_llm"):
        with st.spinner("Calling local Qwen3-VL..."):
            r = generate_copy({"favorite_category": A.favorite_category, "loyalty_tier": A.loyalty_tier}, "discount", disc)
        st.info(f"**{r['source']}** · “{r['copy']}” · audit passed = {r['audit']['passed']}")
    st.markdown("---")

    # =================================================================== stage 6
    st.markdown("### Stage 6 · Serving & portfolio impact (Flask API / simulator)")
    sims = {d_: S.simulate(d_, g.lcb_alpha, g.margin_floor, g.ghost_holdout_pct) for d_ in (0.10, 0.20)}
    st.graphviz_chart(dot([
        ("POST /score/single", "τ_margin, CI, quadrant,\ndecision, copy"),
        ("POST /score/batch", "KPIs: net margin,\ncannibalization saved"),
        ("POST /policy/simulate", "depth · LCB · floor · ghost"),
        ("Portfolio", f"{sims[0.10]['n_customers']:,} customers\nGPU tensor simulation"),
    ], STAGE_COLORS[5]))
    st.markdown("**Worked examples - two discount-depth scenarios on the full 50k portfolio**")
    ec = st.columns(2)
    for col, d_ in zip(ec, (0.10, 0.20)):
        s = sims[d_]
        ma, bl = s["policies"]["margin_aware"], s["policies"]["blanket"]
        col.markdown(f"**Discount {d_:.0%}**")
        col.dataframe(pd.DataFrame([
            {"Policy": "Blanket", "Treated": f"{bl['treat_rate']:.0%}", "Net margin": money(bl["incremental_net_margin"]), "ROI": f"{bl['roi']:.2f}"},
            {"Policy": "Churn-risk", "Treated": f"{s['policies']['churn_only']['treat_rate']:.0%}", "Net margin": money(s["policies"]["churn_only"]["incremental_net_margin"]), "ROI": f"{s['policies']['churn_only']['roi']:.2f}"},
            {"Policy": "Margin-aware π*", "Treated": f"{ma['treat_rate']:.0%}", "Net margin": money(ma["incremental_net_margin"]), "ROI": f"{ma['roi']:.2f}"},
        ]), hide_index=True, width="stretch")
        col.caption(f"+{ma['pct_vs_baseline']:.1f}% of baseline portfolio margin · cannibalization saved vs blanket {money(s['cannibalization_saved_vs_blanket'])}")
    st.info("Off-20% depths use the dose-response assumption τ_R(d)=τ_R(d₀)(d/d₀)^κ, κ=0.5 - an assumption, not a learned effect.")
