"""6-tab Streamlit workbench: live NBA decision, 14-day CQL journey, OPE dashboard, artifact gallery/telemetry, math & architecture, end-to-end flow."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from src.data.action_space import get_registry  # noqa: E402
from src.data.synthetic_generator import WinbackSimulator, kpis  # noqa: E402
from src.pipeline.inference_engine import POLICIES, InferenceEngine  # noqa: E402
from src.pipeline.policies import BatchAndBlast, policy_zoo  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.gpu_utils import gpu_telemetry  # noqa: E402
from src.utils.llm_client import get_llm  # noqa: E402
from src.utils.logging_utils import tail_file  # noqa: E402
from src.utils.output_manager import CATEGORIES, EXPECTED_ARTIFACTS, get_output_manager  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#9a9a9a"
POL_COLOR = {"Batch-and-Blast": ORANGE, "Neural-TS": VIOLET, "CQL": AQUA}
st.set_page_config(page_title="Dynamic Win-Back & NBA", layout="wide", page_icon="🎯")
om = get_output_manager()
reg = get_registry()
cfg = load_config()

st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1500px}
div[data-testid="stMetricValue"]{font-size:1.45rem}
.pill{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;margin-right:6px;background:#eef3fb;color:#1c4f93}
.pill.warn{background:#fdeee6;color:#a3470f}.pill.ok{background:#e4f5ec;color:#0b6b2c}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading GPU models…")
def engine() -> InferenceEngine:
    return InferenceEngine()


@st.cache_resource(show_spinner="Preparing simulator…")
def sim_and_zoo():
    e = engine()
    sim = WinbackSimulator(cfg, e.dev)
    return sim, policy_zoo(sim, e.lin, e.neu, e.cql, cfg)


@st.cache_data(show_spinner="Qwen3-VL is writing copy…", ttl=600)
def llm_copy(key: str, req_: dict, arm_: dict, dec_: dict):
    llm = get_llm()
    return (llm.generate_copy(arm_, req_), llm.explain_decision({**dec_, "arm": arm_, "expected_reward": dec_["expected_net_reward"], "context": req_}))


def read_json(cat: str, name: str):
    p = om.path(cat, name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def short(label: str) -> str:
    return label.replace("|", " · ")


try:
    eng = engine()
except Exception as exc:  # noqa: BLE001
    st.error(f"Models not found ({type(exc).__name__}). Run `python scripts/run_e2e.py` first.")
    st.stop()

st.title("🎯 Dynamic Win-Back & Next-Best-Action Orchestration")
tel = gpu_telemetry()
llm_h = get_llm().health()
st.markdown(
    f"<span class='pill ok'>{tel.get('name', 'CPU only')}</span><span class='pill'>VRAM {tel.get('vram_used_gb', 0)}/{tel.get('vram_total_gb', 0)} GB</span>"
    f"<span class='pill {'ok' if llm_h['reachable'] else 'warn'}'>Qwen3-VL-30B-A3B {'online' if llm_h['reachable'] else 'offline → templates'}</span>"
    f"<span class='pill'>{reg.n_arms} arms = 180 touch + holdout</span>", unsafe_allow_html=True)

T1, T2, T3, T4, T5, T6 = st.tabs(["1 · Live NBA Decision", "2 · 14-Day CQL Journey", "3 · OPE & Policy Comparison",
                                  "4 · Artifacts & GPU Telemetry", "5 · Math & Architecture", "6 · End-to-End Flow"])

# =============================================================================================== TAB 1
with T1:
    st.subheader("Live NBA decision & guardrail simulator")
    left, right = st.columns([1, 2.4], gap="large")
    with left:
        st.markdown("**Customer profile**")
        industry = st.selectbox("Industry", ["ecommerce", "hospitality"], key="t1_ind")
        days = st.slider("Days dormant", 270, 720, 400, key="t1_days")
        ltv = st.slider("Historical LTV", 50, 3000, 600, 10, key="t1_ltv")
        gm = st.slider("Gross margin %", 10, 60, 40, key="t1_gm")
        touches = st.slider("Touches in last 7 days", 0, 8, 1, key="t1_tch")
        streak = st.slider("Unopened streak", 0, 10, 1, key="t1_str")
        hour = st.slider("Local hour", 0, 23, 9, key="t1_hr")
        season = st.slider("Seasonal booking/buying window (days to peak)", -90, 120, 10, key="t1_sea")
        c1, c2, c3 = st.columns(3)
        sms = c1.toggle("SMS opt-in", True, key="t1_sms")
        push = c2.toggle("Push opt-in", True, key="t1_push")
        email = c3.toggle("Email opt-in", True, key="t1_em")
        pref = st.selectbox("Preferred channel", ["email", "sms", "push"], key="t1_pref")
        policy = st.radio("Policy", list(POLICIES), index=1, horizontal=True, key="t1_pol")
        want_llm = st.checkbox("Generate live copy + diagnostics with Qwen3-VL", True, key="t1_llm")
    req = {"user_id": "ui-demo", "days_dormant": days, "historical_ltv": ltv, "gross_margin_rate": gm / 100, "touches_last_7d": touches,
           "unopened_streak": streak, "sms_opt_in": sms, "push_opt_in": push, "email_opt_in": email, "local_hour": hour,
           "seasonality_delta_days": season, "preferred_channel": pref, "industry": industry}
    dec = eng.decide(req, policy, explore=False)
    with right:
        a = dec["selected_arm"]
        m = st.columns(5)
        m[0].metric("Selected arm", "No-Touch" if dec["is_holdout"] else f"{a['channel']} · {a['offer_label']}")
        m[1].metric("Creative / window", "—" if dec["is_holdout"] else f"{a['theme']} · {a['window']}")
        m[2].metric("Expected net reward", f"{dec['expected_net_reward']:.2f}")
        m[3].metric("Clipped propensity", f"{dec['propensity']:.3f}")
        ok = dec["latency_ms"] < 25
        m[4].metric("Inference latency", f"{dec['latency_ms']:.1f} ms", "within 25 ms SLA" if ok else "SLA miss", delta_color="normal" if ok else "inverse")
        n_blocked = len(dec["masked_arms"])
        st.markdown(f"**Allowed vs. masked arms** — {dec['n_allowed_arms']} allowed (incl. holdout), {n_blocked} masked of {reg.n_arms - 1} touch arms")
        blocked = {m_["arm_id"]: m_["reasons"] for m_ in dec["masked_arms"]}
        rows = [f"{ch}·{w}" for ch in reg.channels for w in reg.windows]
        Z = np.zeros((len(rows), len(reg.offers)))
        H = [[""] * len(reg.offers) for _ in rows]
        for arm in reg.arms[1:]:
            i = rows.index(f"{arm.channel}·{arm.window}")
            j = reg.offers.index(arm.offer)
            if arm.arm_id not in blocked:
                Z[i, j] += 1
            else:
                for r_ in blocked[arm.arm_id]:
                    if r_ not in H[i][j]:
                        H[i][j] += (", " if H[i][j] else "") + r_
        text = [[f"{int(Z[i, j])}/4" for j in range(len(reg.offers))] for i in range(len(rows))]
        hover = [[("blocked: " + H[i][j]) if H[i][j] else "open" for j in range(len(reg.offers))] for i in range(len(rows))]
        fig = go.Figure(go.Heatmap(z=Z, x=[f"{o} ({int(d * 100)}%)" for o, d in zip(reg.offers, reg.discounts)], y=rows, text=text, texttemplate="%{text}",
                                   customdata=hover, hovertemplate="%{y} | %{x}<br>%{customdata}<extra></extra>",
                                   colorscale=[[0, "#f6d5c5"], [0.01, "#cfe3f8"], [1, BLUE]], zmin=0, zmax=4, showscale=False, xgap=2, ygap=2))
        if not dec["is_holdout"]:
            jx, iy = reg.offers.index(a["offer_tier"]), rows.index(f"{a['channel']}·{a['window']}")
            fig.add_shape(type="rect", x0=jx - .5, x1=jx + .5, y0=iy - .5, y1=iy + .5, line=dict(color="#191919", width=3))
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"),
                          xaxis_title="Offer tier (cells = allowed creative themes of 4; red = fully masked; outline = selected arm)")
        st.plotly_chart(fig, width="stretch")
        s1, s2 = st.columns([1, 1.5])
        with s1:
            ms = pd.DataFrame({"rule": list(dec["masked_summary"]), "n": list(dec["masked_summary"].values())})
            fb = go.Figure(go.Bar(x=ms["n"], y=ms["rule"], orientation="h", marker_color=ORANGE, text=ms["n"], textposition="outside"))
            fb.update_layout(height=290, margin=dict(l=0, r=60, t=30, b=0), title="Guardrail violations (arm count; arms can break several)",
                             title_font_size=13, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fb, width="stretch")
        with s2:
            if policy == "cql":
                alts = pd.DataFrame(dec["top_alternatives"])
                fp = go.Figure(go.Bar(x=alts["expected_net_reward"], y=[short(l) for l in alts["label"]], orientation="h",
                                      marker_color=[AQUA] + [GRAY] * (len(alts) - 1)))
                fp.update_layout(title="CQL Q-values of top allowed arms", title_font_size=13)
            else:
                ps = eng.posterior_summary(req, policy, 500, 7)
                fp = go.Figure()
                for k, (aid, lab) in enumerate(zip(ps["arms"], ps["labels"])):
                    sel = aid == dec["arm_id"]
                    fp.add_trace(go.Box(x=ps["draws"][:, k], name=short(lab)[:34], orientation="h", boxpoints=False,
                                        marker_color=BLUE if sel else (GRAY if aid != 0 else "#555555"), line_width=2 if sel else 1))
                fp.update_layout(title=f"{'Linear' if policy == 'linear_ts' else 'Neural'}-TS posterior reward distributions",
                                 title_font_size=13, showlegend=False)
            fp.update_layout(height=290, margin=dict(l=0, r=10, t=30, b=0), yaxis=dict(autorange="reversed"), xaxis_title="Net reward")
            st.plotly_chart(fp, width="stretch")
        with st.expander(f"Masked arms with exact violations ({n_blocked})"):
            st.dataframe(pd.DataFrame([{"arm": m_["label"], "violations": ", ".join(m_["reasons"])} for m_ in dec["masked_arms"]]),
                         width="stretch", height=240)
        st.markdown("**Qwen3-VL-30B-A3B-Instruct creative & diagnostics**")
        if want_llm:
            copy, why = llm_copy(json.dumps([req, policy, dec["arm_id"]], sort_keys=True), req, a,
                                 {k: dec[k] for k in ("masked_summary", "top_alternatives", "propensity", "expected_net_reward")})
            cc, dd = st.columns(2)
            with cc:
                st.caption(f"Copy · source: {copy['source']}")
                if dec["is_holdout"]:
                    st.info("No-Touch holdout: nothing is sent to this customer.")
                else:
                    st.markdown(f"**{a['channel'].upper()} subject:** {copy.get('subject', '')}")
                    st.write(copy.get("body", ""))
            with dd:
                st.caption(f"Diagnostic explanation · source: {why['source']}")
                st.write(why["text"])
        else:
            st.caption("Enable the checkbox to call the local model.")

# =============================================================================================== TAB 2
with T2:
    st.subheader("Multi-step journey: Batch-and-Blast vs. Contextual Bandit (Neural-TS) vs. Offline RL (CQL)")
    st.caption("Same customer, same random numbers, 14 daily decision points on the ground-truth simulator. "
               "KPIs average 300 replicate customers; the day-by-day trace is replicate #0.")
    p1, p2, p3, p4 = st.columns(4)
    j_ltv = p1.slider("LTV", 100, 3000, 700, 50, key="j_ltv")
    j_dorm = p2.slider("Days dormant", 270, 700, 380, key="j_d")
    j_ind = p3.selectbox("Industry", ["ecommerce", "hospitality"], key="j_i")
    j_pref = p4.selectbox("Preferred channel", ["email", "sms", "push"], key="j_p")
    q1, q2, q3, q4 = st.columns(4)
    j_gm = q1.slider("Gross margin %", 15, 60, 40, key="j_gm")
    j_sea = q2.slider("Days to seasonal peak", -60, 100, 20, key="j_s")
    j_t = q3.slider("Initial touches in last 7d", 0, 4, 1, key="j_t")
    j_sms = q4.toggle("SMS opt-in", True, key="j_sms")
    sim, zoo = sim_and_zoo()
    N = 300
    base = eng.to_ctx({"days_dormant": j_dorm, "historical_ltv": j_ltv, "gross_margin_rate": j_gm / 100, "touches_last_7d": j_t, "unopened_streak": 1,
                       "sms_opt_in": j_sms, "local_hour": 10, "seasonality_delta_days": j_sea, "preferred_channel": j_pref})
    ctx0 = base.repeat(N, 1)
    hid = {"elasticity": torch.ones(N, device=eng.dev), "taste": torch.zeros(N, 4, device=eng.dev),
           "typ_hour": torch.full((N,), 10.0, device=eng.dev), "industry": torch.full((N,), float(j_ind == "hospitality"), device=eng.dev)}
    runs = {"Batch-and-Blast": (BatchAndBlast().act, False), "Neural-TS": (zoo["Neural-TS (GPU)"].act, True), "CQL": (zoo["Offline CQL (GPU)"].act, True)}
    out = {n: sim.rollout(fn, ctx0, hid, seed=2024, trace_users=1, respect_guardrails=gr) for n, (fn, gr) in runs.items()}
    kd = pd.DataFrame([{"policy": n, **{k: v for k, v in kpis(r).items() if k != "n_users"}} for n, r in out.items()]).set_index("policy")
    kd.columns = ["conversion rate", "net reward / user", "net margin / user", "incentive cost / user", "opt-out rate", "touches / user"]
    st.dataframe(kd.style.format("{:.3f}"), width="stretch")
    cols = st.columns(3)
    for col, (name, r) in zip(cols, out.items()):
        tr = {t["day"]: t for t in r["trace"]}
        days_ = list(range(14))
        disc = [(float(reg.discount[tr[d]["arm"]]) * 100 if d in tr and tr[d]["arm"] != 0 else 0) for d in days_]
        kind = [("holdout" if tr[d]["arm"] == 0 else "touch") if d in tr else "ended" for d in days_]
        f = go.Figure()
        f.add_trace(go.Bar(x=days_, y=disc, name="offer %",
                           marker_color=[POL_COLOR[name] if k == "touch" else ("#dddddd" if k == "holdout" else "#f4f4f4") for k in kind],
                           hovertext=[(short(reg.describe(tr[d]["arm"])["label"]) if d in tr else "journey ended") for d in days_], hoverinfo="text+y"))
        f.add_trace(go.Scatter(x=[d for d in days_ if d in tr], y=[tr[d]["touches_7d"] * 5 for d in days_ if d in tr], mode="lines+markers",
                               line=dict(color="#191919", width=1.5, dash="dot"), name="touches 7d (x5)"))
        f.update_layout(height=250, title=f"{name}: offer % per day (grey = holdout)", title_font_size=13, margin=dict(l=0, r=0, t=30, b=0),
                        yaxis_title="discount %", xaxis_title="Day", legend=dict(orientation="h", y=-0.35))
        col.plotly_chart(f, width="stretch")
    rows_ = []
    for d in range(14):
        row = {"Day": d + 1}
        for name, r in out.items():
            t = {x["day"]: x for x in r["trace"]}.get(d)
            if t is None:
                row[name] = "— journey ended"
            else:
                lab = "No-Touch (holdout)" if t["arm"] == 0 else short(reg.describe(t["arm"])["label"])
                ev = " ✅ converted" if t["conv"] else (" ⛔ opted out" if t["opt"] else (" 👆 click" if t["click"] else ""))
                row[name] = f"{lab}{ev} [n7d={int(t['touches_7d'])}, unopened={int(t['streak'])}]"
        rows_.append(row)
    st.dataframe(pd.DataFrame(rows_).set_index("Day"), width="stretch", height=540)
    cq = {t["day"]: t for t in out["CQL"]["trace"]}
    first_offer = next((d + 1 for d in sorted(cq) if cq[d]["arm"] and reg.discount[cq[d]["arm"]] > 0), None)
    first_content = next((d + 1 for d in sorted(cq) if cq[d]["arm"] and reg.discount[cq[d]["arm"]] == 0), None)
    back_off = sum(1 for d in cq if cq[d]["arm"] == 0)
    st.info(f"CQL (replicate #0): first content-only touch on day {first_content or '—'}, first incentive on day {first_offer or '—'}, "
            f"and {back_off} holdout/back-off day(s) while the journey was active.")

# =============================================================================================== TAB 3
with T3:
    st.subheader("Off-policy evaluation & policy comparison")
    ope = read_json("metrics", "ope_evaluation_summary.json")
    kp = om.path("metrics", "policy_kpi_comparison.csv")
    kdf = pd.read_csv(kp) if kp.exists() else None
    if ope:
        st.caption(f"{ope['n_rows']:,} held-out decisions · weight clip c_max={ope['c_max']} · {ope['n_bootstrap']} user-clustered bootstrap resamples · "
                   "units: expected net reward per decision. ◆ = simulator ground truth.")
        names = list(ope["policies"])
        fig = go.Figure()
        for est, col in (("SNIPS", BLUE), ("DM", ORANGE), ("DR", AQUA)):
            v = [ope["policies"][n][est]["estimate"] for n in names]
            fig.add_trace(go.Bar(y=names, x=v, orientation="h", name=est, marker_color=col,
                                 error_x=dict(type="data", symmetric=False, array=[ope["policies"][n][est]["ci_high"] - x for n, x in zip(names, v)],
                                              arrayminus=[x - ope["policies"][n][est]["ci_low"] for n, x in zip(names, v)], color="#191919", thickness=1.2)))
        fig.add_trace(go.Scatter(y=names, x=[ope["policies"][n]["true_value"] for n in names], mode="markers", name="simulator truth",
                                 marker=dict(symbol="diamond", size=11, color="white", line=dict(color="#191919", width=2))))
        fig.update_layout(barmode="group", height=480, yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title="Expected net reward / decision (95% CI)", legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
        tab = pd.DataFrame([{"policy": n, **{f"{e} [95% CI]": f"{ope['policies'][n][e]['estimate']:.3f} [{ope['policies'][n][e]['ci_low']:.3f}, {ope['policies'][n][e]['ci_high']:.3f}]"
                                            for e in ("IPS", "SNIPS", "DM", "DR")},
                            "true value": round(ope["policies"][n]["true_value"], 3), "ESS": round(ope["policies"][n]["diagnostics"]["ess"])} for n in names]).set_index("policy")
        st.dataframe(tab, width="stretch")
    if kdf is not None:
        st.markdown("**Closed-loop 14-day KPIs** (6,000 held-out simulated customers, common random numbers)")
        show = kdf.rename(columns={"conversion_rate": "conv. rate", "net_reward_per_user": "net reward/user", "net_margin_per_user": "net margin/user",
                                   "incentive_cost_per_user": "incentive cost/user", "optout_rate": "opt-out rate", "touches_per_user": "touches/user",
                                   "conv_lift_vs_blast_pct": "conv. lift vs blast %", "optout_change_vs_blast_pct": "opt-out change vs blast %",
                                   "conv_lift_vs_heuristic_pct": "conv. lift vs heuristic %",
                                   "optout_change_vs_heuristic_pct": "opt-out change vs heuristic %"}).drop(columns=["conversion_se", "net_reward_se", "n_users"])
        st.dataframe(show.set_index("policy").style.format("{:.3f}"), width="stretch")
        b_ = kdf.set_index("policy")
        lc = st.columns(3)
        for col, pol in zip(lc, ["Linear-TS (GPU)", "Neural-TS (GPU)", "Offline CQL (GPU)"]):
            col.metric(pol, f"conv {b_.loc[pol, 'conv_lift_vs_blast_pct']:+.1f}% · opt-out {b_.loc[pol, 'optout_change_vs_blast_pct']:+.0f}%",
                       f"net reward {b_.loc[pol, 'net_reward_per_user']:.2f}/user vs blast {b_.loc['Batch-and-Blast', 'net_reward_per_user']:.2f}", delta_color="off")
        st.caption("Lift and opt-out change are relative to Batch-and-Blast. The spec targets (+10–20% conversion, −30% opt-out) are reported as measured, not assumed.")
        pa = om.path("plots", "uplift_vs_optout_pareto.png")
        if pa.exists():
            st.image(str(pa), width="stretch")
    with st.expander("Run live OPE through the engine (smaller bootstrap)"):
        if st.button("Evaluate now", key="live_ope"):
            with st.spinner("Running SNIPS / DM / DR on GPU…"):
                r = eng.evaluate_ope(["heuristic", "linear_ts", "neural_ts", "cql"], 200, 20000)
            st.dataframe(pd.DataFrame({n: {**{e: round(v[e]["estimate"], 3) for e in ("IPS", "SNIPS", "DM", "DR")}, "true": round(v["true_value"], 3)}
                                       for n, v in r["policies"].items()}).T, width="stretch")

# =============================================================================================== TAB 4
with T4:
    st.subheader("Artifacts gallery, feature visualizations & GPU telemetry")
    t = gpu_telemetry()
    g = st.columns(5)
    g[0].metric("Device", t.get("name", "CPU"))
    g[1].metric("CUDA / AMP", f"{t.get('cuda_version', '—')} / {t.get('amp_dtype', '—')}")
    g[2].metric("VRAM used", f"{t.get('vram_used_gb', 0)} GB", f"of {t.get('vram_total_gb', 0)} GB", delta_color="off")
    g[3].metric("Torch allocated", f"{t.get('torch_allocated_mb', 0)} MB")
    g[4].metric("Models loaded", str(len(POLICIES)))
    lat = read_json("metrics", "inference_latency_bench.json")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        if lat:
            rows2 = [{"device": d, "policy": p, **{k: round(v[k], 2) for k in ("p50", "p95", "p99")}} for d in ("gpu", "cpu") if d in lat for p, v in lat[d].items()]
            st.markdown(f"**Decision latency benchmark (ms)** — SLA {lat['sla_ms']} ms · GPU P99 pass: **{lat['sla_pass_gpu']}**")
            st.dataframe(pd.DataFrame(rows2), width="stretch", hide_index=True)
    with c2:
        st.markdown("**Live latency probe**")
        if st.button("Probe 50 decisions", key="probe"):
            ls = [eng.decide({"days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4}, "neural_ts")["latency_ms"] for _ in range(50)]
            st.metric("P50 / P95 (ms)", f"{np.percentile(ls, 50):.1f} / {np.percentile(ls, 95):.1f}")
    st.markdown("---")
    cat = st.radio("Image gallery", ["plots", "feature_visualizations"], horizontal=True, key="gal")
    imgs = sorted((om.root / cat).glob("*.png"))
    pick = st.multiselect("Show", [p.name for p in imgs], default=[p.name for p in imgs], key=f"gal_pick_{cat}")
    cols = st.columns(2)
    for i, p in enumerate([p for p in imgs if p.name in pick]):
        with cols[i % 2]:
            st.image(str(p), caption=p.name, width="stretch")
    st.markdown("---")
    st.markdown("**Metrics tables (`outputs/metrics/`)**")
    mfiles = [p for p in sorted((om.root / "metrics").glob("*")) if p.name != ".gitkeep"]
    mp = st.selectbox("File", [p.name for p in mfiles], key="mfile")
    pth = om.path("metrics", mp)
    if mp.endswith(".csv"):
        st.dataframe(pd.read_csv(pth), width="stretch")
    elif mp.endswith(".jsonl"):
        st.dataframe(pd.read_json(pth, lines=True).tail(60), width="stretch")
    else:
        st.json(json.loads(pth.read_text(encoding="utf-8")), expanded=1)
    st.markdown("**Log tails (`outputs/logs/`)**")
    lf = st.selectbox("Log", [p.name for p in sorted((om.root / "logs").glob("*")) if p.name != ".gitkeep"], key="logf")
    st.code(tail_file(str(om.path("logs", lf)), 25)[-6000:] or "(empty)", language="text")

# =============================================================================================== TAB 5
MATH = [
    ("1 · Factored joint context-action representation",
     r"\phi(\mathbf{x}_t, a) = \left[ \mathbf{x}_t \;\middle|\; \mathbf{z}_a \;\middle|\; \mathrm{vec}\!\left(\mathbf{x}_t \otimes \mathbf{z}_{\mathrm{channel}(a)}\right) \right] \in \mathbb{R}^d,\quad \mathbf{z}_a = [\mathbf{e}_{\mathrm{channel}} | \mathbf{e}_{\mathrm{offer}} | \mathbf{e}_{\mathrm{theme}} | \mathbf{e}_{\mathrm{window}}]",
     "$a=0$ is the persistent No-Touch / Holdout arm (all-zero channel/offer/theme/window blocks plus a holdout flag). Here $d = 19 + 16 + 19\\cdot 3 = 92$."),
    ("2 · Margin- and fatigue-adjusted net reward",
     r"R_t = \mathbb{I}(\mathrm{Convert}_t)\big(M_t - C_{\mathrm{offer}}(a_t) - C_{\mathrm{channel}}(a_t)\big) - \lambda_{\mathrm{unsub}}\,\mathbb{I}(\mathrm{OptOut}_t)\,\widehat{\mathrm{pLTV}}_t + \gamma_{\mathrm{engage}}\,\mathbb{I}(\mathrm{Click}_t \wedge \neg\mathrm{Convert}_t)",
     "$M_t$ gross order margin, $C_{offer}$ discount/points liability, $C_{channel}$ delivery/ad cost; $\\lambda_{unsub}\\widehat{pLTV}$ prices a permanent channel opt-out."),
    ("3 · Deterministic action masking and ε-floor propensity",
     r"\mathcal{A}_t = \{a \in \mathcal{A} \mid \mathrm{Cap}(\mathbf{x}_t,a)=1 \wedge \mathrm{OptIn}(\mathbf{x}_t,a)=1 \wedge \mathrm{QuietHrs}(\mathbf{x}_t,a)=1 \wedge \mathbb{E}[M_t - C_{\mathrm{offer}}(a)\mid\mathbf{x}_t]\ge\tau_{\mathrm{margin}}\}\cup\{a_{\mathrm{holdout}}\}",
     "Safety argument: the holdout is always a member, so $\\mathcal A_t\\neq\\emptyset$; every learned policy argmaxes over $\\mathcal A_t$ only, hence a violating arm has probability exactly $0$ (see the guardrail audit)."),
    ("", r"p(a_t\mid\mathbf{x}_t) = (1-\epsilon)\,\mathbb{P}_\pi\!\big(a_t=\arg\max_{a\in\mathcal{A}_t}\tilde r_{t,a}\big) + \frac{\epsilon}{|\mathcal{A}_t|}",
     "The ε-floor gives positive logging propensity on all of $\\mathcal A_t$, which is what makes IPS/DR unbiased."),
    ("4 · GPU Linear Thompson Sampling (Bayesian ridge)",
     r"\mathbf{B}_t = \lambda\mathbf{I}_d + \sum_{s<t}\phi_s\phi_s^\top,\qquad \hat{\boldsymbol\theta}_t = \mathbf{B}_t^{-1}\sum_{s<t}\phi_s R_s",
     "Precision and mean live on the GPU in float64; online feedback is a rank-1 update."),
    ("", r"\mathbf{B}_t=\mathbf{L}_t\mathbf{L}_t^\top,\quad \tilde{\boldsymbol\theta}_t=\hat{\boldsymbol\theta}_t+v\,\mathbf{L}_t^{-\top}\boldsymbol\xi,\ \boldsymbol\xi\sim\mathcal N(\mathbf 0,\mathbf I_d),\qquad a_t=\arg\max_{a\in\mathcal A_t}\phi(\mathbf x_t,a)^\top\tilde{\boldsymbol\theta}_t",
     "Sampling uses one triangular solve (`torch.linalg.solve_triangular`) instead of an explicit inverse."),
    ("5 · Neural Thompson Sampling (deep features + Bayesian last layer)",
     r"\mathbf{B}_{\mathrm{last}}=\lambda\mathbf I+\sum_s \tilde h_s\tilde h_s^\top,\quad \hat{\boldsymbol\theta}_{\mathrm{last}}=\mathbf B_{\mathrm{last}}^{-1}\sum_s\tilde h_sR_s,\quad \tilde h=[h_\psi(\mathbf x_t,\mathbf z_a);1]",
     "$h_\\psi\\in\\mathbb R^{m}$ is a residual GPU backbone trained with MSE + L2 (AdamW weight decay, bf16 AMP); the final layer carries an exact Bayesian linear posterior."),
    ("6 · Conservative Q-Learning for sequential multi-touch win-back",
     r"\min_\theta\ \alpha_{\mathrm{CQL}}\Big(\mathbb{E}_{\mathbf s\sim\mathcal D}\big[\log\!\!\sum_{a\in\mathcal A(\mathbf s)}\!\exp Q_\theta(\mathbf s,a)\big]-\mathbb{E}_{(\mathbf s,a)\sim\mathcal D}[Q_\theta(\mathbf s,a)]\Big)+\tfrac12\,\mathbb{E}_{(\mathbf s,a,r,\mathbf s')\sim\mathcal D}\Big[\big(Q_\theta(\mathbf s,a)-\mathcal B^\pi Q_{\bar\theta}(\mathbf s,a)\big)^2\Big]",
     "Log-sum-exp and the Bellman max range over the masked set $\\mathcal A(\\mathbf s)$, so the learned policy never bootstraps from guardrail-violating arms."),
    ("7 · Off-policy evaluation: SNIPS and Doubly Robust",
     r"\hat V_{\mathrm{SNIPS}}(\pi_e)=\frac{\sum_{i=1}^N w_iR_i}{\sum_{i=1}^N w_i},\qquad w_i=\min\!\Big(c_{\max},\frac{\pi_e(a_i\mid\mathbf x_i)}{\pi_0(a_i\mid\mathbf x_i)}\Big)",
     "Self-normalisation removes the scale sensitivity of IPS at the price of a small bias."),
    ("", r"\hat V_{\mathrm{DR}}(\pi_e)=\frac1N\sum_{i=1}^N\Big[\sum_{a\in\mathcal A_i}\pi_e(a\mid\mathbf x_i)\hat\mu(\mathbf x_i,a)+\frac{\mathbb I(a_i=\pi_e(\mathbf x_i))}{\pi_0(a_i\mid\mathbf x_i)}\big(R_i-\hat\mu(\mathbf x_i,a_i)\big)\Big]",
     "Unbiased if either $\\hat\\mu$ (GPU XGBoost) or $\\pi_0$ is correct. For stochastic target policies the indicator is replaced by the clipped ratio $w_i$."),
]
with T5:
    st.subheader("Mathematical formulation & system architecture")
    for title, latex, note in MATH:
        if title:
            st.markdown(f"#### {title}")
        st.latex(latex)
        st.markdown(note)
    st.markdown("---")
    st.markdown("#### Architecture")
    st.code("""context x_t --> feature engineering --> Action Masking Layer A_t (opt-in | caps | quiet hrs | margin floor | fatigue)
                                   |                          |
                                   v                          v
                 Linear-TS / Neural-TS / CQL (GPU)     masked arms + reasons
                                   |
                argmax over A_t --> eps-floor --> propensity clip --> (Qwen3-VL copy + diagnostics)
                                   |
     delayed reward --> /api/v1/feedback --> rank-1 posterior update --> outputs/models/ checkpoint
     logged data --> GPU XGBoost mu_hat, pi0_hat --> SNIPS / DM / DR OPE --> outputs/metrics/ + plots/""", language="text")
    st.markdown("#### `outputs/` artifact manifest")
    audit = om.audit()
    present = om.list_artifacts()
    man = [{"category": c, "file": f, "mandated": f in EXPECTED_ARTIFACTS.get(c, []), "size_kb": round(om.path(c, f).stat().st_size / 1024, 1)}
           for c in CATEGORIES for f in present[c]]
    st.dataframe(pd.DataFrame(man), width="stretch", hide_index=True, height=300)
    miss = {c: a["missing"] for c, a in audit.items() if a["missing"] and c != "screenshots"}
    st.markdown(f"<span class='pill {'ok' if not miss else 'warn'}'>{'all mandated artifacts present (screenshots are produced by the capture script)' if not miss else 'missing: ' + str(miss)}</span>",
                unsafe_allow_html=True)
    st.markdown("#### Interactive API schema explorer")
    from api.app import create_app
    cl = create_app().test_client()
    spec = cl.get("/apispec.json").get_json()
    paths = [(m.upper(), p) for p, v in spec["paths"].items() for m in v]
    sel = st.selectbox("Endpoint", [f"{m} {p}" for m, p in paths], index=1, key="api_sel")
    meth, path = sel.split(" ", 1)
    node = spec["paths"][path][meth.lower()]
    st.markdown(f"**{node.get('summary', '')}** — {node.get('description', '')}")
    body = next((p["schema"] for p in node.get("parameters", []) if p.get("in") == "body"), None)
    txt = None
    if body:
        st.json(body["properties"], expanded=False)
        example = ({"user_id": "ui-api", "days_dormant": 400, "historical_ltv": 600, "gross_margin_rate": 0.4, "policy": "linear_ts"} if ("decide" in path or "copy" in path)
                   else ({"arm_id": 28, "converted": True, "gross_margin": 40, "user_id": "ui-demo"} if "feedback" in path else {"n_bootstrap": 100, "max_rows": 5000}))
        txt = st.text_area("Request body (JSON)", json.dumps(example, indent=2), height=170, key="api_body")
    if st.button("Send request (in-process)", key="api_send"):
        t0 = time.perf_counter()
        r = cl.get(path) if meth == "GET" else cl.post(path, json=json.loads(txt or "{}"))
        st.caption(f"HTTP {r.status_code} · {(time.perf_counter() - t0) * 1000:.0f} ms")
        js = r.get_json()
        if isinstance(js, dict) and "masked_arms" in js:
            js = {**{k: v for k, v in js.items() if k != "masked_arms"}, "masked_arms": f"{len(js['masked_arms'])} arms (omitted)"}
        st.json(js, expanded=2)


# =============================================================================================== TAB 6
with T6:
    from ui.flow_tab import load_flow, render
    _flow = load_flow()
    if _flow is None:
        st.warning("`outputs/metrics/end_to_end_flow.json` not found - run `python scripts/run_e2e.py` first.")
    else:
        render(_flow)
