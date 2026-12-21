"""Tab 6 renderer: end-to-end flow from ``outputs/metrics/end_to_end_flow.json`` (worked examples + metrics at every stage)."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

FLOW_PATH = Path(__file__).resolve().parents[1] / "outputs" / "metrics" / "end_to_end_flow.json"
COLORS = {"No-Touch (Holdout only)": "#9a9a9a", "Batch-and-Blast": "#f47230", "Rule-Based Heuristic": "#f2a600", "Linear-TS (GPU)": "#257de0",
          "Neural-TS (GPU)": "#6a4ce2", "Offline CQL (GPU)": "#00b894", "Random (guardrailed)": "#c9c9c9", "Myopic Oracle (upper bound)": "#008a17"}
STAGE_SHORT = ["Data", "Features φ", "Masking", "Training", "Decision", "LLM copy", "Feedback", "OPE", "Rollouts"]
CSS = """<style>
.ft{border-collapse:collapse;width:100%;font-size:.82rem;margin:.2rem 0 .6rem}
.ft th{background:#eef3fb;color:#1c4f93;text-align:left;padding:4px 8px;border-bottom:1px solid #c9d7ee}
.ft td{padding:4px 8px;border-bottom:1px solid #e6e9ef;vertical-align:top}
.ft tr:last-child td{border-bottom:none}
.flowbar{display:flex;gap:4px;margin:.4rem 0 1rem;flex-wrap:wrap}
.flowbar span{background:#257de0;color:#fff;padding:5px 12px;border-radius:14px;font-size:.8rem}
.flowbar span:not(:last-child)::after{content:" →";opacity:.7}
.mcard{background:#f6f8fc;border:1px solid #e1e7f3;border-radius:8px;padding:8px 12px;margin-bottom:8px}
.mcard .l{font-size:.72rem;color:#5b6676}.mcard .v{font-size:.98rem;font-weight:600;color:#1a2433}
.st-ok{color:#0b6b2c;font-weight:600}.st-no{color:#a3470f;font-weight:600}
</style>"""


def html_table(t: dict[str, Any]) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in t["columns"])
    rows = "".join("<tr>" + "".join(f"<td>{html.escape(str(c)).replace('**', '')}</td>" for c in r) + "</tr>" for r in t["rows"])
    return f"<table class='ft'><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def metric_cards(metrics: list[dict[str, str]], cols: int = 4) -> None:
    cs = st.columns(cols)
    for i, m in enumerate(metrics):
        cs[i % cols].markdown(f"<div class='mcard'><div class='l'>{html.escape(m['label'])}</div><div class='v'>{html.escape(m['value'])}</div></div>", unsafe_allow_html=True)


def load_flow() -> dict[str, Any] | None:
    return json.loads(FLOW_PATH.read_text(encoding="utf-8")) if FLOW_PATH.exists() else None


def _bar(chart: list[dict[str, Any]], key: str, title: str, fmt: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=[c["policy"].replace(" (GPU)", "").replace(" (upper bound)", "") for c in chart], y=[c[key] for c in chart],
                           marker_color=[COLORS.get(c["policy"], "#999") for c in chart], text=[format(c[key], fmt) for c in chart], textposition="outside", cliponaxis=False))
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=45, b=10), showlegend=False, plot_bgcolor="white", yaxis=dict(gridcolor="#eceff4", zeroline=True, zerolinecolor="#999"))
    fig.update_xaxes(tickangle=-25)
    return fig


def render(flow: dict[str, Any]) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.subheader("End-to-end flow: data → features → guardrails → models → decision → copy → feedback → OPE → rollouts")
    st.markdown("<div class='flowbar'>" + "".join(f"<span>{i + 1} {n}</span>" for i, n in enumerate(STAGE_SHORT)) + "</div>", unsafe_allow_html=True)
    st.caption(f"Generated {flow['generated']} by `scripts/run_e2e.py` on {flow['overall']['gpu']} · every number below is read from `outputs/metrics/end_to_end_flow.json`, "
               "i.e. measured on the simulator, not hand-written. Three customer archetypes (A, B, C) are traced through each customer-level stage.")

    o = flow["overall"]
    st.markdown("### Overall metrics")
    metric_cards(o["headline"], cols=6)
    st.markdown("**Scorecard against the brief's targets**")
    sc = o["scorecard"]
    st.markdown(html_table(sc), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(_bar(o["chart"], "net_reward", "Net reward per user (14-day closed loop)", ".2f"), width="stretch")
    c2.plotly_chart(_bar(o["chart"], "optout", "Opt-out rate (lower is better)", ".1%"), width="stretch")
    with st.expander("Full 14-day KPI table (6,000 simulated customers)", expanded=True):
        st.markdown(html_table(o["kpi_table"]), unsafe_allow_html=True)

    st.markdown("### The three worked customers")
    prof_cols = ["id", "name", "industry", "days_dormant", "historical_ltv", "gross_margin_rate", "touches_last_7d", "unopened_streak", "local_hour", "preferred_channel"]
    rows = [[c["id"], c["name"], c["industry"], c["profile"]["days_dormant"], c["profile"]["historical_ltv"], f"{c['profile']['gross_margin_rate']:.0%}",
             c["profile"]["touches_last_7d"], c["profile"]["unopened_streak"], c["profile"]["local_hour"], c["profile"]["preferred_channel"]] for c in flow["customers"]]
    st.markdown(html_table({"columns": ["id", "archetype", "industry", "days dormant", "LTV", "margin", "touches 7d", "unopened", "local hour", "preferred channel"], "rows": rows}), unsafe_allow_html=True)

    for s in flow["stages"]:
        with st.container(border=True):
            st.markdown(f"#### {s['title']}  <span class='pill ok'>{html.escape(s['headline'])}</span>", unsafe_allow_html=True)
            st.markdown(s["blurb"])
            st.markdown("**Stage metrics**")
            metric_cards(s["metrics"], cols=4)
            if s.get("metric_table"):
                st.markdown(html_table(s["metric_table"]), unsafe_allow_html=True)
            st.markdown(f"**Worked examples ({len(s['examples'])})**")
            cols = st.columns(len(s["examples"]) if len(s["examples"]) <= 3 else 1)
            for i, ex in enumerate(s["examples"]):
                with cols[i % len(cols)]:
                    st.markdown(f"**{html.escape(ex['title'])}**")
                    st.markdown(html_table(ex), unsafe_allow_html=True)
                    if ex.get("note"):
                        st.caption(ex["note"])
