"""Rewrite the README block between <!-- FLOW:START --> and <!-- FLOW:END --> from outputs/metrics/end_to_end_flow.json.

Run after ``python scripts/run_e2e.py`` so the README numbers always equal the Streamlit tab's numbers.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- FLOW:START -->", "<!-- FLOW:END -->"


def md_table(t: dict) -> str:
    esc = lambda c: str(c).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "| " + " | ".join(esc(c) for c in t["columns"]) + " |\n|" + "---|" * len(t["columns"]) + "\n" + "".join("| " + " | ".join(esc(c) for c in r) + " |\n" for r in t["rows"])


def build(flow: dict) -> str:
    o = flow["overall"]
    out = [f"### Overall metrics\n\nMeasured on {o['gpu']} with {o['n_users']:,} simulated dormant customers; generated {flow['generated']}.\n\n"]
    out.append("| " + " | ".join(m["label"] for m in o["headline"]) + " |\n|" + "---|" * len(o["headline"]) + "\n| " + " | ".join(m["value"] for m in o["headline"]) + " |\n\n")
    out.append("**Scorecard against the brief's targets**\n\n" + md_table(o["scorecard"]) + "\n**14-day closed-loop KPIs (6,000 customers, common random numbers)**\n\n" + md_table(o["kpi_table"]) + "\n")
    out.append("### Worked customers (traced through every customer-level stage)\n\n" + md_table({"columns": ["id", "archetype", "industry", "days dormant", "LTV", "margin", "touches 7d", "unopened", "local hour", "preferred channel"],
               "rows": [[c["id"], c["name"], c["industry"], c["profile"]["days_dormant"], c["profile"]["historical_ltv"], f"{c['profile']['gross_margin_rate']:.0%}", c["profile"]["touches_last_7d"],
                         c["profile"]["unopened_streak"], c["profile"]["local_hour"], c["profile"]["preferred_channel"]] for c in flow["customers"]]}) + "\n")
    for s in flow["stages"]:
        out.append(f"### {s['title']}\n\n{s['blurb']}\n\n**Stage metrics**\n\n" + md_table({"columns": ["metric", "value"], "rows": [[m["label"], m["value"]] for m in s["metrics"]]}) + "\n")
        if s.get("metric_table"):
            out.append(md_table(s["metric_table"]) + "\n")
        for i, ex in enumerate(s["examples"], 1):
            out.append(f"**Example {i}: {ex['title']}**\n\n" + md_table(ex) + (f"\n_{ex['note']}_\n" if ex.get("note") else "") + "\n")
    out.append("![End-to-end flow tab](outputs/screenshots/streamlit_tab6_end_to_end_flow.png)\n")
    return "".join(out)


def main() -> None:
    flow = json.loads((ROOT / "outputs/metrics/end_to_end_flow.json").read_text(encoding="utf-8"))
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8")
    block = f"{START}\n{build(flow)}{END}"
    if START in txt:
        txt = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: block, txt, flags=re.S)
    else:
        marker = "## Results ("
        i = txt.index(marker)
        txt = txt[:i] + "## End-to-end flow with worked examples and per-stage metrics\n\n" + block + "\n\n" + txt[i:]
    p.write_text(txt, encoding="utf-8")
    print(f"README flow block written ({len(block):,} chars)")


if __name__ == "__main__":
    main()
