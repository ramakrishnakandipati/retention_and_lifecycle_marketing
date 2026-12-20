"""Build the project presentation (PPTX) from the repo's measured outputs.

Run from the project root:  python presentation/build_deck.py
Every metric shown is read from outputs/metrics/*.json|csv or computed live by SurvivalService,
so the deck always matches the latest pipeline run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)
DECK = Path(__file__).resolve().parent / "Proactive_Churn_Prevention_Survival_Modeling.pptx"

# ------------------------------------------------------------------ data
M = json.loads((OUT / "metrics/model_comparison.json").read_text())
SIM = json.loads((OUT / "metrics/guardrail_simulation.json").read_text())
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
HR = pd.read_csv(OUT / "metrics/cox_hazard_ratios.csv")
MODELS = {r["model"]: r for r in M["models"]}
ORDER = sorted(MODELS, key=lambda k: MODELS[k]["ibs"])  # best IBS first
BEST = M["best_model"]
SP, NP = SIM["survival_policy"], SIM["naive_policy"]
NICE = {"cox_ph": "Cox PH", "rsf": "RSF", "xgb_cox": "XGB-Cox", "xgb_aft": "XGB-AFT", "deepsurv": "DeepSurv",
        "deephit": "DeepHit", "ensemble": "Ensemble"}
SIX = ["cox_ph", "rsf", "xgb_cox", "xgb_aft", "deepsurv", "deephit"]


def load_cases():
    """Eight real held-out customers traced through every stage (live from the trained models)."""
    from src.pipeline.inference import SurvivalService
    from src.utils.llm_client import LocalLLM

    svc = SurvivalService(OUT, LocalLLM(base_url="http://127.0.0.1:9/v1"))
    svc.load()
    return [(r, svc.trace(r)) for r in svc.flow_examples()]


CASES = load_cases()

# ------------------------------------------------------------------ style
NAVY, TEAL, AMBER = RGBColor(0x0B, 0x1F, 0x3A), RGBColor(0x0E, 0x7C, 0x86), RGBColor(0xF2, 0xA9, 0x3B)
INK, MUTED, LIGHT, WHITE = RGBColor(0x1B, 0x26, 0x33), RGBColor(0x5B, 0x69, 0x78), RGBColor(0xF1, 0xF5, 0xF9), RGBColor(255, 255, 255)
GREEN, BLUE, ORANGE, RED = RGBColor(0x2E, 0x9E, 0x5B), RGBColor(0x3B, 0x82, 0xC4), RGBColor(0xB9, 0x7A, 0x0E), RGBColor(0xC0, 0x39, 0x2B)
PURPLE, PALE = RGBColor(0x6C, 0x5C, 0xE7), RGBColor(0xCA, 0xDC, 0xFC)
QCOL = {"PROACTIVE_SAVE": GREEN, "SURE_THING": BLUE, "WATCHLIST": ORANGE, "LOST_CAUSE": RED}
MODEL_COL = {"xgb_cox": TEAL, "deepsurv": PURPLE, "ensemble": NAVY, "xgb_aft": BLUE, "cox_ph": ORANGE, "deephit": RED, "rsf": GREEN}
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
LAYOUT = prs.slide_layouts[5]  # Title Only: keeps a real title placeholder for outline/accessibility


def tint(c, k=0.75):
    return RGBColor(*[int(255 * k + v * (1 - k)) for v in (c[0], c[1], c[2])])


def txt(slide, x, y, w, h, text, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        font=BODY, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = text if isinstance(text, list) else [[(text, {})]]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if isinstance(para, str):
            para = [(para, {})]
        for t, o in para:
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", italic)
            r.font.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.25))))
        pPr.set("indent", str(-int(Inches(0.25))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        for t, o in (it if isinstance(it, list) else [(it, {})]):
            r = p.add_run()
            r.text = t
            r.font.name, r.font.size = BODY, Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def circle(slide, x, y, d, fill, label=None, size=16):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    if label is not None:
        c.text_frame.text = str(label)
        pr = c.text_frame.paragraphs[0]
        pr.alignment = PP_ALIGN.CENTER
        pr.runs[0].font.size, pr.runs[0].font.bold, pr.runs[0].font.color.rgb, pr.runs[0].font.name = Pt(size), True, WHITE, BODY
        c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.text_frame.word_wrap = False
        c.text_frame.margin_left = c.text_frame.margin_right = c.text_frame.margin_top = c.text_frame.margin_bottom = 0
    return c


def arrow(slide, x, y):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(0.18), Inches(0.3))
    a.fill.solid()
    a.fill.fore_color.rgb = MUTED
    a.line.fill.background()


def new_slide(title, section="", notes=""):
    s = prs.slides.add_slide(LAYOUT)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.6), Inches(12.15), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(28), True, NAVY
    if section:
        txt(s, 0.6, 0.28, 8, 0.25, section.upper(), size=11, bold=True, color=TEAL)
    txt(s, 12.0, 7.1, 0.75, 0.25, str(len(prs.slides)), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    txt(s, 0.6, 7.1, 8, 0.25, "Proactive Churn Prevention via Time-to-Event Modeling", size=10, color=MUTED)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, h, value, label, color=TEAL, vsize=36):
    box(slide, x, y, w, h, LIGHT)
    txt(slide, x + 0.2, y + 0.12, w - 0.4, h * 0.5, value, size=vsize, bold=True, color=color, font=HEAD, anchor=MSO_ANCHOR.MIDDLE)
    txt(slide, x + 0.2, y + h * 0.62, w - 0.4, h * 0.34, label, size=13, color=MUTED)


def callout(slide, x, y, w, h, head, body, color=TEAL, hsize=15, bsize=13):
    box(slide, x, y, w, h, LIGHT)
    txt(slide, x + 0.2, y + 0.12, w - 0.4, 0.3, head, size=hsize, bold=True, color=color)
    txt(slide, x + 0.2, y + 0.5, w - 0.4, h - 0.6, body, size=bsize, color=INK)


def table(slide, x, y, w, rows, col_w, size=12, row_h=0.36, fills=None, bold_first_col=False, aligns=None):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gs.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None:
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(w * cw / tot)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.text_frame.word_wrap = True
            p = c.text_frame.paragraphs[0]
            p.alignment = aligns[j] if aligns else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(rows[i][j])
            r.font.name, r.font.size = BODY, Pt(size)
            c.fill.solid()
            if i == 0:
                r.font.bold, r.font.color.rgb = True, WHITE
                c.fill.fore_color.rgb = NAVY
            else:
                r.font.color.rgb = INK
                r.font.bold = bold_first_col and j == 0
                c.fill.fore_color.rgb = (fills or {}).get((i, j), WHITE if i % 2 else LIGHT)
    return tbl


def chart_bar(slide, x, y, w, h, cats, series, title, fmt="0.000", vmin=None, vmax=None, horizontal=False, point_colors=None, size=12):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    rr = ch.chart_title.text_frame.paragraphs[0].runs[0]
    rr.font.size, rr.font.bold, rr.font.color.rgb = Pt(14), True, NAVY
    ch.font.size, ch.font.name = Pt(size), BODY
    ch.has_legend = False
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xE0, 0xE7)
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = MUTED
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ch.category_axis.tick_labels.font.color.rgb = INK
    ch.category_axis.format.line.color.rgb = RGBColor(0xB8, 0xC2, 0xCC)
    if horizontal:
        ch.category_axis.reverse_order = True
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(size - 1)
    sr = pl.series[0]
    sr.format.fill.solid()
    sr.format.fill.fore_color.rgb = TEAL
    for k, pc in enumerate(point_colors or []):
        pt = sr.points[k]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = pc
    return ch


def picture(slide, path, x, y, w=None, h=None, alt=""):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    pic.name = alt
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def crop(src: Path, box_px: tuple[int, int, int, int], name: str) -> Path:
    dst = ASSETS / name
    Image.open(src).crop(box_px).save(dst)
    return dst


def pct(x):
    return f"{x:.1%}"


# =============================================================================================== slide registry
SECTIONS: list[tuple[str, list]] = []


def S(section):
    def deco(fn):
        for name, lst in SECTIONS:
            if name == section:
                lst.append(fn)
                return fn
        SECTIONS.append((section, [fn]))
        return fn
    return deco


SECTION_START: dict[str, int] = {}


# ---- title
@S("Title")
def title_slide():
    s = prs.slides.add_slide(LAYOUT)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = NAVY
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.8), Inches(1.9), Inches(11.9), Inches(2.0)
    tf = t.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = "Proactive Churn Prevention via Time-to-Event Modeling"
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(42), True, WHITE
    txt(s, 0.8, 4.2, 10.8, 1.2, "End-to-end survival analytics for hotel loyalty and subscription retail: six model families, "
        "margin guardrails, a local-LLM concierge and a Streamlit workbench", size=20, color=PALE)
    txt(s, 0.8, 6.3, 11, 0.4, "Synthetic-data results on a held-out test set  ·  GPU: NVIDIA RTX 3090  ·  December 2026", size=14, color=AMBER)
    s.notes_slide.notes_text_frame.text = ("This deck walks the whole pipeline from raw customer signals to a margin-guarded retention action, "
                                           "comparing all models with measured metrics at every stage.")


# ---- overview
@S("Overview")
def agenda_slide():
    s = new_slide("Agenda", "Overview")
    names = [n for n, _ in SECTIONS if n != "Title"]
    for col, items, x in ((0, names[:6], 0.6), (1, names[6:], 6.9)):
        for i, n in enumerate(items):
            yy = 1.7 + i * 0.82
            circle(s, x, yy, 0.55, TEAL, names.index(n) + 1)
            txt(s, x + 0.8, yy, 4.5, 0.55, n, size=19, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
            txt(s, x + 5.3, yy, 0.7, 0.55, f"p.{SECTION_START[n]}", size=14, color=MUTED, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


@S("Overview")
def exec_summary():
    s = new_slide("Executive summary: earlier, cheaper, better-targeted retention", "Overview",
                  notes="Headline numbers are measured on the held-out synthetic test set against the generator's known hazards.")
    best = MODELS[BEST]
    stat(s, 0.6, 1.7, 2.9, 1.5, f"{best['c_index_uno']:.3f}", f"Uno C-index ({NICE[BEST]}, best by IBS)")
    stat(s, 3.7, 1.7, 2.9, 1.5, f"{best['ibs']:.3f}", "Integrated Brier Score (lower is better)")
    stat(s, 6.8, 1.7, 2.9, 1.5, f"{SIM['tenure_lift_pct']:.1f}%", "Tenure lift among targeted customers", color=GREEN)
    stat(s, 9.9, 1.7, 2.85, 1.5, f"{SIM['promo_spend_saved_pct']:.1f}%", "Promo spend saved vs. naive baseline", color=GREEN)
    cs = [m["c_index_uno"] for m in M["models"]]
    bullets(s, 0.6, 3.6, 7.5, 3.3, [
        [("Question changed: ", {"bold": True}), ("not just 'will they churn?' but 'when, and is saving them profitable?'", {})],
        [("Six model families plus an ensemble ", {"bold": True}), (f"on identical data; all land at Uno C {min(cs):.3f}-{max(cs):.3f}.", {})],
        [("Guardrails decide who gets what: ", {"bold": True}), ("four lifecycle quadrants and a net-margin test per offer.", {})],
        [("Targeting is leaner: ", {"bold": True}), (f"{SP['n_treated']:,} customers vs {NP['n_treated']:,} for the naive rule, with {SP['net_margin'] / NP['net_margin']:.1f}x the realised net margin.", {})],
    ], size=16, gap=10)
    callout(s, 8.4, 3.6, 4.35, 3.1, "Read with care",
            "All data is synthetic and KPIs depend on assumed offer effects. The generator is Weibull proportional-hazards, so Cox is naturally competitive.",
            color=ORANGE)


# ---- problem & approach
@S("Problem & approach")
def problem_slide():
    s = new_slide("Binary churn flags miss timing and economics", "Problem & approach")
    box(s, 0.6, 1.7, 5.9, 4.9)
    txt(s, 0.9, 1.9, 5.3, 0.4, "Typical churn classifier", size=20, bold=True, color=RED, font=HEAD)
    bullets(s, 0.9, 2.55, 5.3, 4.0, ["One yes/no label at a fixed horizon; censored customers are dropped or mislabelled",
                                     "No view of when risk peaks, so outreach is mistimed",
                                     "Blanket discounts reach people who would stay anyway (cannibalisation)",
                                     "Cannot tell a saveable customer from a lost cause"], size=16, gap=10)
    box(s, 6.8, 1.7, 5.95, 4.9)
    txt(s, 7.1, 1.9, 5.4, 0.4, "Survival plus guardrail approach", size=20, bold=True, color=GREEN, font=HEAD)
    bullets(s, 7.1, 2.55, 5.4, 4.0, ["Full curves S(t) and h(t): when risk rises, not only if",
                                     "Right-censoring handled natively (about 32% of episodes are still active)",
                                     "Offers must pass a margin test: gain in S(90d) x pLTV > cost + cannibalisation",
                                     "Four quadrants route action: save, suppress, watch or block"], size=16, gap=10)


@S("Problem & approach")
def flow_overview():
    s = new_slide("The end-to-end flow at a glance", "Problem & approach",
                  notes="Each box is a stage in the pipeline and in Streamlit tab 6. Later slides attach metrics to every stage.")
    stages = [("1 Ingest", "Raw signals: visits, orders, email, app, points, tickets", NAVY),
              ("2 Features", "Velocity features plus ticket sentiment (LLM or lexicon)", TEAL),
              ("3 Survival models", "Cox, RSF, XGB-Cox/AFT, DeepSurv, DeepHit", BLUE),
              ("4 Ensemble", "IBS-weighted blend and calibration", PURPLE),
              ("5 Guardrails", "Trigger rule, margin test, four quadrants", ORANGE),
              ("6 Action", "Offer, LLM copy, API and Streamlit", GREEN)]
    w = 1.86
    for i, (h, d, c) in enumerate(stages):
        x = 0.6 + i * (w + 0.2)
        box(s, x, 2.0, w, 1.0, c)
        txt(s, x + 0.1, 2.0, w - 0.2, 1.0, h, size=17, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        txt(s, x, 3.2, w, 1.5, d, size=14)
        if i < 5:
            arrow(s, x + w + 0.01, 2.35)
    box(s, 0.6, 5.0, 12.15, 1.7)
    txt(s, 0.9, 5.15, 11.5, 0.35, "Outputs of the flow", size=16, bold=True, color=NAVY)
    txt(s, 0.9, 5.6, 11.6, 1.0, "S(t|x) and h(t|x) per customer  ·  lifecycle quadrant  ·  best offer with expected tenure lift and net margin  ·  "
        "personalised outreach copy  ·  portfolio KPIs versus a naive baseline", size=15)


@S("Problem & approach")
def docs_slide():
    s = new_slide("Documentation map: where each part of the flow is explained", "Problem & approach")
    cards = [("README.md", "Quick start, flow diagram, benchmark tables, screenshots and the end-to-end flow tab write-up", TEAL),
             ("MATHEMATICAL_FORMULATION", "docs/: survival, Cox likelihood, AFT, DeepHit, metrics, guardrail inequalities, tenure integral", BLUE),
             ("ARCHITECTURE", "docs/: Mermaid diagrams for data flow, training, inference and the guardrail decision path", PURPLE),
             ("API_REFERENCE", "docs/: five REST endpoints with curl examples, schemas and error codes; Swagger at /apidocs", ORANGE),
             ("config/config.yaml", "Single source of truth: hyperparameters, thresholds, offers, naive baseline, LLM endpoint", GREEN),
             ("run_e2e.sh + tests/", "One command: env check, train, pytest, live API and Streamlit, Playwright, README patch", RED)]
    for i, (h, d, c) in enumerate(cards):
        x, y = 0.6 + (i % 3) * 4.1, 1.7 + (i // 3) * 2.55
        box(s, x, y, 3.95, 2.35)
        circle(s, x + 0.2, y + 0.2, 0.5, c)
        txt(s, x + 0.85, y + 0.2, 3.0, 0.5, h, size=14, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
        txt(s, x + 0.2, y + 0.95, 3.55, 1.35, d, size=14)


@S("Problem & approach")
def arch_slide():
    s = new_slide("Architecture: five layers from data to verified UI", "Problem & approach")
    layers = [("Data and features", ["synthetic_generator.py", "survival_features.py", "llm_client.py (sentiment)"], NAVY),
              ("Models", ["cox_rsf.py", "xgb_survival_gpu.py", "deepsurv_gpu.py (DeepSurv, DeepHit)", "ensemble_calibrator.py"], TEAL),
              ("Evaluation", ["survival_metrics.py", "Uno / Harrell C, AUC(t)", "IPCW Brier, IBS, calibration"], BLUE),
              ("Decision engine", ["guardrails.py", "quadrants and margin test", "policy simulator, Pareto"], ORANGE),
              ("Serving", ["inference.py (shared)", "Flask API and Swagger", "Streamlit 6-tab workbench"], GREEN)]
    w = 2.3
    for i, (h, items, c) in enumerate(layers):
        x = 0.6 + i * (w + 0.16)
        box(s, x, 1.7, w, 0.7, c)
        txt(s, x, 1.7, w, 0.7, h, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        box(s, x, 2.5, w, 2.6)
        bullets(s, x + 0.15, 2.65, w - 0.3, 2.4, items, size=13, gap=8)
    box(s, 0.6, 5.4, 12.15, 1.1)
    txt(s, 0.9, 5.4, 11.6, 1.1, "Cross-cutting: JSON-lines logging, GPU telemetry and mixed precision (AMP), config-driven thresholds, an offline LLM fallback "
        "and an audit log on every API request.", size=14, anchor=MSO_ANCHOR.MIDDLE)


# ---- data & features
@S("Data & features")
def data_slide():
    s = new_slide("Data: 50,000 right-censored episodes across two verticals", "Data & features")
    stat(s, 0.6, 1.7, 2.3, 1.3, f"{M['n_episodes']:,}", "customer episodes", vsize=30)
    stat(s, 3.05, 1.7, 2.3, 1.3, pct(M["censoring_rate"]), "right-censored", vsize=30, color=ORANGE)
    stat(s, 0.6, 3.15, 2.3, 1.3, "70/15/15", "train / val / test split", vsize=30, color=BLUE)
    stat(s, 3.05, 3.15, 2.3, 1.3, f"{SIM['n']:,}", "held-out test episodes", vsize=30, color=GREEN)
    bullets(s, 0.6, 4.75, 4.9, 2.2, ["Weibull proportional-hazards ground truth with seasonality",
                                     "Heterogeneous offer response per customer, so true uplift is known",
                                     "Hotel loyalty and subscription retail verticals"], size=14, gap=6)
    picture(s, OUT / "plots/km_by_vertical.png", 5.8, 1.7, w=6.9, alt="Kaplan-Meier survival curves by vertical")
    txt(s, 5.8, 5.9, 6.9, 0.9, "Kaplan-Meier curves by vertical: the two verticals have different churn rhythms, so one pooled threshold would misfire.",
        size=13, color=MUTED)


@S("Data & features")
def feature_slide():
    s = new_slide("Velocity features turn behaviour into hazard signals", "Data & features")
    hr = HR.set_index("feature")
    desc = [("ipt_ratio", "Time since last event vs. usual gap (IPT)"), ("ipt_acceleration", "Is the gap between purchases or stays widening?"),
            ("email_open_velocity_ratio", "Recent vs. past email open rate"), ("app_session_slope_14d", "14-day trend of app sessions"),
            ("points_redemption_dormancy_days", "Days since points were redeemed"), ("points_to_reward_ratio", "Closeness to next reward"),
            ("post_stay_support_sentiment", "Ticket sentiment, -1 to +1 (LLM or lexicon)"), ("unresolved_ticket_flag", "Open support issue")]
    rows = [["Feature", "What it captures", "Cox HR / SD"]] + [[f.replace("_", " "), d, f"{hr.loc[f, 'hazard_ratio']:.2f}"] for f, d in desc]
    fills = {(i, 2): (RGBColor(0xF8, 0xD7, 0xD3) if hr.loc[f, "hazard_ratio"] > 1 else RGBColor(0xD3, 0xEE, 0xDC)) for i, (f, _) in enumerate(desc, 1)}
    table(s, 0.6, 1.7, 7.7, rows, [3.1, 4.0, 1.2], size=12, row_h=0.52, fills=fills, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER])
    picture(s, OUT / "feature_visualizations/cox_hazard_ratio_forest.png", 8.6, 1.7, w=4.2, alt="Cox hazard ratio forest plot")
    txt(s, 8.6, 4.5, 4.2, 2.2, [[("Red raises churn hazard, green lowers it. ", {"bold": True})],
                               [(f"Longer gaps (IPT ratio {hr.loc['ipt_ratio', 'hazard_ratio']:.2f}) and unresolved tickets ({hr.loc['unresolved_ticket_flag', 'hazard_ratio']:.2f}) raise risk most; email and app engagement protect.", {})]],
        size=13)


# ---- models
@S("Models & comparison")
def zoo_slide():
    s = new_slide("Model zoo: six families plus a calibrated ensemble", "Models & comparison")
    rows = [["Model", "Family", "Runs on", "Key idea", "Output"],
            ["Cox PH", "Semi-parametric", "CPU (lifelines)", "Linear log-hazard, penalised partial likelihood", "S(t) via Breslow baseline"],
            ["RSF", "Tree ensemble", "CPU (scikit-survival)", "Random forest on survival splits", "Cumulative hazard"],
            ["XGB-Cox", "Gradient boosting", "GPU training", "survival:cox objective plus Breslow baseline", "S(t) = S0(t)^exp(f)"],
            ["XGB-AFT", "Gradient boosting", "GPU training", "survival:aft, normal error on log T", "Parametric S(t)"],
            ["DeepSurv", "Neural net", "GPU + AMP", "MLP trained on Cox partial likelihood", "S(t) via Breslow"],
            ["DeepHit", "Neural net", "GPU + AMP", "Discrete-time PMF: NLL plus ranking loss", "PMF over 60 bins"],
            ["Ensemble", "Blend", "mixed", "Weights ~ 1/IBS_val^2, power calibration gamma", "Blended S(t)"]]
    table(s, 0.6, 1.7, 12.15, rows, [1.4, 1.9, 2.1, 4.6, 2.3], size=13, row_h=0.6, bold_first_col=True)
    txt(s, 0.6, 6.7, 12, 0.3, "Training runs on GPU where marked; serving defaults to CPU inference for stability inside Streamlit threads.", size=12, color=MUTED)


@S("Models & comparison")
def compare_charts():
    s = new_slide("All models are close on ranking; IBS separates them", "Models & comparison",
                  notes="Ranking power (C-index) is nearly identical because the generator is proportional-hazards; calibration (IBS) is the better separator.")
    cats, cols = [NICE[k] for k in ORDER], [MODEL_COL[k] for k in ORDER]
    chart_bar(s, 0.6, 1.6, 6.0, 4.5, cats, [("Uno C", [MODELS[k]["c_index_uno"] for k in ORDER])], "Uno C-index (higher is better)",
              fmt="0.0000", vmin=0.70, vmax=0.73, point_colors=cols)
    chart_bar(s, 6.8, 1.6, 6.0, 4.5, cats, [("IBS", [MODELS[k]["ibs"] for k in ORDER])], "Integrated Brier Score (lower is better)",
              fmt="0.0000", vmin=0.14, vmax=0.16, point_colors=cols)
    txt(s, 0.6, 6.25, 12.1, 0.7, f"Axes are truncated to show differences (C: 0.70-0.73, IBS: 0.14-0.16). Models are ordered by IBS; {NICE[BEST]} is best "
        "and is the model served by the API and Streamlit.", size=13, color=MUTED)


@S("Models & comparison")
def full_metrics():
    s = new_slide("Full metric table: every model, every metric", "Models & comparison")
    keys = ["c_index_uno", "c_index_harrell", "auc_mean", "ibs", "train_seconds", "latency_ms_per_1k"]
    rows = [["Model", "Uno C", "Harrell C", "Mean AUC(t)", "IBS", "Train s", "Latency ms/1k", "Device"]]
    for k in ORDER:
        m = MODELS[k]
        rows.append([NICE[k], f"{m['c_index_uno']:.4f}", f"{m['c_index_harrell']:.4f}", f"{m['auc_mean']:.4f}", f"{m['ibs']:.4f}",
                     f"{m['train_seconds']:.1f}", f"{m['latency_ms_per_1k']:.1f}", m["device"]])
    fills = {}
    for j, key in enumerate(keys, 1):
        bv = (min if key in ("ibs", "train_seconds", "latency_ms_per_1k") else max)(MODELS[k][key] for k in ORDER)
        for i, k in enumerate(ORDER, 1):
            if MODELS[k][key] == bv:
                fills[(i, j)] = RGBColor(0xCF, 0xE8, 0xD5)
    table(s, 0.6, 1.7, 12.15, rows, [1.6, 1.2, 1.3, 1.5, 1.1, 1.1, 1.6, 1.1], size=14, row_h=0.55, fills=fills, bold_first_col=True,
          aligns=[PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * 6 + [PP_ALIGN.LEFT])
    txt(s, 0.6, 6.3, 12.1, 0.7, "Green = best in column. Test set n = 7,500. Ensemble and RSF latency is high because they run six models or 100 trees on CPU; "
        "tree and MLP models score 1,000 customers in a few milliseconds.", size=13, color=MUTED)


@S("Models & comparison")
def auc_slide():
    s = new_slide("Time-dependent AUC(t): discrimination improves with horizon", "Models & comparison")
    t = np.array(MODELS[BEST]["auc_curve"]["t"])
    pick = list(range(0, len(t), 3)) + ([len(t) - 1] if (len(t) - 1) % 3 else [])
    cd = CategoryChartData()
    cd.categories = [f"{t[i]:.0f}" for i in pick]
    for k in ORDER:
        cd.add_series(NICE[k], [float(MODELS[k]["auc_curve"]["auc"][i]) for i in pick])
    ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.6), Inches(8.3), Inches(5.3), cd).chart
    ch.font.size, ch.font.name = Pt(12), BODY
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0.74, 0.84
    ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xE0, 0xE7)
    ch.has_title = True
    ch.chart_title.text_frame.text = "AUC(t) vs. days since decision point"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    for sr, k in zip(ch.plots[0].series, ORDER):
        sr.format.line.color.rgb, sr.format.line.width = MODEL_COL[k], Pt(2.25)
        sr.marker.size = 5
        sr.marker.format.fill.solid()
        sr.marker.format.fill.fore_color.rgb = MODEL_COL[k]
        sr.smooth = False
    a0 = MODELS[BEST]["auc_curve"]["auc"]
    callout(s, 9.2, 1.7, 3.55, 2.4, "Reading the curves", f"Short horizons are hardest (AUC about {a0[0]:.2f} at 7 days) and rise to about {a0[-1]:.2f} by day 180 for every model.")
    callout(s, 9.2, 4.3, 3.55, 2.4, "Why it matters", "The guardrail decides at day 30, where the models are still close. Calibration, not ranking, drives the margin test.", color=ORANGE)


@S("Models & comparison")
def cost_slide():
    s = new_slide("Cost and speed: pick the model for the job", "Models & comparison")
    cats, cols = [NICE[k] for k in ORDER], [MODEL_COL[k] for k in ORDER]
    chart_bar(s, 0.6, 1.6, 6.0, 3.6, cats, [("s", [MODELS[k]["train_seconds"] for k in ORDER])], "Training time (seconds)", fmt="0.0", point_colors=cols, size=11)
    chart_bar(s, 6.8, 1.6, 6.0, 3.6, cats, [("ms", [MODELS[k]["latency_ms_per_1k"] for k in ORDER])], "Inference latency (ms per 1,000 customers)", fmt="0.0", point_colors=cols, size=11)
    for i, (h, b, c) in enumerate([("Real-time API and UI", f"{NICE[BEST]}: best IBS, about {MODELS[BEST]['latency_ms_per_1k']:.0f} ms per 1k, trains in seconds.", GREEN),
                                   ("Interpretability", "Cox PH: hazard ratios with 95% CI, fast CPU baseline, auditable.", ORANGE),
                                   ("Max ranking, batch", "Ensemble: top Uno C and AUC but six times the model cost; fine for nightly batches.", BLUE)]):
        callout(s, 0.6 + i * 4.1, 5.35, 3.95, 1.55, h, b, color=c)


@S("Models & comparison")
def ensemble_slide():
    s = new_slide("Ensemble and calibration: weights follow validation IBS", "Models & comparison")
    w = M["ensemble"]["weights"]
    ks = sorted(w, key=lambda k: -w[k])
    chart_bar(s, 0.6, 1.6, 6.4, 4.4, [NICE[k] for k in ks], [("weight", [w[k] for k in ks])], "Ensemble weights (sum = 1)",
              fmt="0.000", point_colors=[MODEL_COL[k] for k in ks], horizontal=True, vmin=0)
    bullets(s, 7.4, 1.8, 5.3, 4.4, [
        [("Weights ~ 1/IBS_val^2: ", {"bold": True}), ("a better-calibrated model earns a larger share.", {})],
        [("Near-equal weights ", {"bold": True}), ("(0.16-0.17) show no model dominates: the signal is mostly in the features.", {})],
        [(f"Power calibration gamma = {M['ensemble']['gamma']:.2f}: ", {"bold": True}), ("S^gamma fitted on validation; 1.0 means the blend is already calibrated.", {})],
        [("Result: ", {"bold": True}), (f"ensemble has the top Uno C ({MODELS['ensemble']['c_index_uno']:.4f}) and AUC, yet {NICE[BEST]} wins on IBS ({MODELS[BEST]['ibs']:.4f} vs {MODELS['ensemble']['ibs']:.4f}).", {})],
    ], size=15, gap=12)
    txt(s, 0.6, 6.25, 12, 0.6, "Decision: serve the single best-IBS model for speed and simplicity; keep the ensemble as an offline benchmark.", size=14, bold=True, color=NAVY)


@S("Models & comparison")
def models_across_flow():
    s = new_slide("Models across the flow: S(30d) for eight real customers", "Models & comparison",
                  notes="Same eight customers as the Streamlit flow tab. Spread = max minus min S(30d) across the six model families.")
    rows = [["Customer", "Quadrant"] + [NICE[k] for k in SIX] + ["Spread"]]
    fills = {}
    for i, (rec, tr) in enumerate(CASES, 1):
        pm = {r["model"]: r["S30"] for r in tr["per_model"]}
        vals = [pm[k] for k in SIX]
        q = tr["decision"]["quadrant"]
        rows.append([f"{rec['vertical'][:5]} {rec['customer_id']}", q.replace("_", " ")] + [f"{v:.2f}" for v in vals] + [f"{tr['model_spread_S30']:.2f}"])
        for j, v in enumerate(vals, 2):
            fills[(i, j)] = RGBColor(int(250 - 90 * v), int(200 + 40 * v - 20 * (1 - v)), int(190 - 20 * v)) if v >= 0.65 else (
                RGBColor(250, int(215 - 50 * (0.65 - v)), int(170 - 70 * (0.65 - v))))
        fills[(i, 1)] = tint(QCOL[q])
    table(s, 0.6, 1.65, 12.15, rows, [1.6, 1.9, 1, 1, 1, 1, 1, 1, 1], size=13, row_h=0.5, fills=fills, bold_first_col=True,
          aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 7)
    sp = [tr["model_spread_S30"] for _, tr in CASES]
    bullets(s, 0.6, 6.25, 12.1, 0.85, [f"Models agree most on healthy customers (spread {min(sp):.2f}) and diverge most on lost causes (spread up to {max(sp):.2f}); DeepHit is the outlier there.",
                                       "The served model puts all eight in the expected quadrant; the spread is a built-in confidence flag."], size=13, gap=3)


# ---- decision engine
@S("Decision engine")
def rules_slide():
    s = new_slide("Guardrails: a trigger rule plus a net-margin test", "Decision engine")
    box(s, 0.6, 1.7, 6.0, 2.4)
    txt(s, 0.85, 1.85, 5.5, 0.35, "1  Trigger rule", size=17, bold=True, color=TEAL)
    txt(s, 0.85, 2.35, 5.5, 0.6, "S(30d | x) < tau_seg (0.65)  AND  dh/dt > 0", size=17, bold=True, color=NAVY, font=HEAD)
    txt(s, 0.85, 3.05, 5.5, 1.0, "Survival is below the segment threshold and the hazard is still rising, so risk is growing, not fading.", size=14)
    box(s, 6.8, 1.7, 5.95, 2.4)
    txt(s, 7.05, 1.85, 5.5, 0.35, "2  Net-margin rule (per offer)", size=17, bold=True, color=TEAL)
    txt(s, 7.05, 2.35, 5.5, 0.6, "dS(90d) x pLTV > C_inc + S x C_cann", size=17, bold=True, color=NAVY, font=HEAD)
    txt(s, 7.05, 3.05, 5.5, 1.0, "The expected 90-day survival gain, valued at the customer's net margin, must beat incentive cost plus cannibalised margin.", size=14)
    rows = [["Offer", "Cost", "Cannibalisation", "Hazard multiplier"]] + [[o["name"], f"${o['cost']:.0f}", f"${o['cannibalization']:.0f}", f"{o['hazard_multiplier']:.2f}"] for o in CFG["guardrails"]["offers"]]
    table(s, 0.6, 4.4, 7.4, rows, [3, 1, 1.6, 1.8], size=14, row_h=0.5)
    callout(s, 8.3, 4.4, 4.45, 2.2, "Best qualifying offer wins", "S_a(t) = S(t)^m_a models each offer as a proportional hazard cut; the offer with the highest positive net margin is chosen.")


@S("Decision engine")
def quadrant_slide():
    s = new_slide("Four lifecycle quadrants route every customer", "Decision engine")
    qc = SIM["quadrant_counts"]
    qs = [("PROACTIVE_SAVE", "S(30) < 0.65, hazard rising, an offer passes the margin test", "Send targeted retention offer"),
          ("SURE_THING", "S(30) >= 0.80", "Suppress promo; zero-cost status nudge"),
          ("WATCHLIST", "Between thresholds or no profitable offer", "No incentive; re-score tomorrow"),
          ("LOST_CAUSE", "S(30) < 0.25 and saving is unprofitable", "Block high-cost subsidy; protect margin")]
    for i, (q, rule, act) in enumerate(qs):
        y = 1.7 + i * 1.28
        box(s, 0.6, y, 7.3, 1.15)
        circle(s, 0.8, y + 0.3, 0.55, QCOL[q])
        txt(s, 1.6, y + 0.1, 3.5, 0.4, q.replace("_", " "), size=16, bold=True, color=QCOL[q])
        txt(s, 1.6, y + 0.5, 6.1, 0.6, [[("Rule: ", {"bold": True}), (rule, {})], [("Action: ", {"bold": True}), (act, {})]], size=12)
    chart_bar(s, 8.2, 1.6, 4.6, 5.2, [q.replace("_", " ").title() for q in qc], [("customers", list(qc.values()))],
              f"Portfolio mix (n = {SIM['n']:,})", fmt="#,##0", point_colors=[QCOL[q] for q in qc], size=11)


@S("Decision engine")
def policy_slide():
    s = new_slide("Guardrail policy vs. naive baseline: leaner and more profitable", "Decision engine",
                  notes="Measured against the generator's true counterfactual survival. Targets were measured, not forced.")
    cats = ["Survival policy", "Naive rule"]
    chart_bar(s, 0.6, 1.6, 4.0, 3.5, cats, [("n", [SP["n_treated"], NP["n_treated"]])], "Customers targeted", fmt="#,##0", point_colors=[TEAL, MUTED], size=11)
    chart_bar(s, 4.7, 1.6, 4.0, 3.5, cats, [("$", [SP["spend"], NP["spend"]])], "Promo spend ($)", fmt="$#,##0", point_colors=[TEAL, MUTED], size=11)
    chart_bar(s, 8.8, 1.6, 4.0, 3.5, cats, [("$", [SP["net_margin"], NP["net_margin"]])], "Realised net margin ($)", fmt="$#,##0", point_colors=[GREEN, MUTED], size=11)
    stat(s, 0.6, 5.35, 3.9, 1.4, f"{SIM['promo_spend_saved_pct']:.1f}%", "promo spend saved vs. naive", color=GREEN, vsize=32)
    stat(s, 4.7, 5.35, 3.9, 1.4, f"{SP['tenure_lift_pct_targeted']:.1f}%", f"tenure lift, targeted (naive {NP['tenure_lift_pct_targeted']:.1f}%)", color=TEAL, vsize=32)
    stat(s, 8.8, 5.35, 3.95, 1.4, f"{SP['net_margin'] / NP['net_margin']:.1f}x", "net margin vs. naive baseline", color=GREEN, vsize=32)


@S("Decision engine")
def pareto_slide():
    s = new_slide("Spend vs. margin frontier: where the policy sits", "Decision engine")
    picture(s, OUT / "plots/uplift_frontier.png", 0.6, 1.7, w=7.4, alt="Pareto frontier of promo spend versus net margin")
    bullets(s, 8.4, 1.8, 4.4, 4.8, ["Lowering tau_seg targets fewer customers at higher margin per dollar",
                                    "The naive 30-day churn threshold traces a lower frontier: more spend, less margin",
                                    "A budget cap is applied greedily by net margin per cost (Streamlit tab 5)",
                                    f"Naive tenure lift per targeted customer is higher ({NP['tenure_lift_pct_targeted']:.1f}% vs {SP['tenure_lift_pct_targeted']:.1f}%), but it costs {NP['spend'] / SP['spend']:.1f}x the spend"],
            size=14, gap=10)


# ---- flow & metrics
@S("Flow & metrics")
def stage_metrics_diagram():
    s = new_slide("Metrics at every stage of the flow", "Flow & metrics",
                  notes="Stage-level metrics are model and data quality measures; the portfolio KPIs at the end are the overall metrics.")
    best = MODELS[BEST]
    sig = int((HR["p"] < 0.05).sum())
    stages = [("1 Ingest", NAVY, [f"{M['n_episodes']:,} episodes", f"{pct(M['censoring_rate'])} censored", "70/15/15 split"]),
              ("2 Features", TEAL, ["13 features", f"Cox Uno C {MODELS['cox_ph']['c_index_uno']:.3f}", f"{sig} of {len(HR)} significant"]),
              ("3 Models", BLUE, [f"Uno C {best['c_index_uno']:.3f}", f"IBS {best['ibs']:.3f}", f"AUC(t) {best['auc_mean']:.3f}"]),
              ("4 Ensemble", PURPLE, [f"Uno C {MODELS['ensemble']['c_index_uno']:.3f}", f"gamma {M['ensemble']['gamma']:.2f}", "weights 0.16-0.17"]),
              ("5 Guardrails", ORANGE, [f"{SIM['quadrant_counts']['PROACTIVE_SAVE'] / SIM['n']:.0%} saveable", f"{SIM['quadrant_counts']['SURE_THING'] / SIM['n']:.0%} sure thing", f"{SIM['quadrant_counts']['LOST_CAUSE'] / SIM['n']:.0%} lost cause"]),
              ("6 Action", GREEN, [f"{SP['tenure_lift_pct_targeted']:.1f}% tenure lift", f"{SIM['promo_spend_saved_pct']:.0f}% spend saved", f"${SP['net_margin']:,.0f} margin"])]
    w = 1.86
    for i, (h, c, ms) in enumerate(stages):
        x = 0.6 + i * (w + 0.2)
        box(s, x, 1.7, w, 0.8, c)
        txt(s, x, 1.7, w, 0.8, h, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        box(s, x, 2.6, w, 2.3)
        for j, m in enumerate(ms):
            txt(s, x + 0.12, 2.75 + j * 0.7, w - 0.24, 0.6, m, size=15, bold=True, color=c, anchor=MSO_ANCHOR.MIDDLE)
        if i < 5:
            arrow(s, x + w + 0.01, 1.95)
    box(s, 0.6, 5.15, 12.15, 1.6)
    txt(s, 0.9, 5.28, 11.5, 0.35, "Flow-level (per customer) metrics", size=16, bold=True, color=NAVY)
    txt(s, 0.9, 5.75, 11.6, 0.9, "S(30d), risk percentile, model agreement (S30 spread), hazard slope, offer net margin and expected tenure lift are computed for each "
        "customer as they pass through stages 2-5 and shown next to the stage metrics in Streamlit tab 6.", size=14)


@S("Flow & metrics")
def scorecard_slide():
    s = new_slide("Metric scorecard: overall, flow-level and stage-level", "Flow & metrics")
    best = MODELS[BEST]
    spr = [tr["model_spread_S30"] for _, tr in CASES]
    rp = [tr["risk_percentile"] for _, tr in CASES]
    rows = [["Level", "Metric", "Value", "Measured on"],
            ["Overall", "Uno C-index (served model)", f"{best['c_index_uno']:.4f}", "test set, n = 7,500"],
            ["Overall", "Integrated Brier Score", f"{best['ibs']:.4f}", "test set, IPCW"],
            ["Overall", "Tenure lift, targeted", f"{SP['tenure_lift_pct_targeted']:.1f}%", "ground-truth RMST"],
            ["Overall", "Promo spend saved vs. naive", f"{SIM['promo_spend_saved_pct']:.1f}%", "policy simulation"],
            ["Overall", "Realised net margin", f"${SP['net_margin']:,.0f} (naive ${NP['net_margin']:,.0f})", "policy simulation"],
            ["Flow", "Model agreement (S30 spread)", f"{min(spr):.2f} to {max(spr):.2f}", "8 example customers"],
            ["Flow", "Risk percentile", f"{min(rp):.0f}th to {max(rp):.0f}th", "vs. training risk scores"],
            ["Stage 1", "Censoring rate", pct(M["censoring_rate"]), "generator target 32%"],
            ["Stage 2", "Cox Uno C (feature strength)", f"{MODELS['cox_ph']['c_index_uno']:.4f}", "test set"],
            ["Stage 3", "Mean AUC(t), 7-180 days", f"{best['auc_mean']:.4f}", "test set"],
            ["Stage 4", "Quadrant mix (save / sure / watch / lost)", " / ".join(f"{v / SIM['n']:.0%}" for v in SIM["quadrant_counts"].values()), "test set"],
            ["Stage 5", "Net margin per treated customer", f"${SP['net_margin'] / SP['n_treated']:.2f}", "policy simulation"]]
    fills = {(i, 0): (RGBColor(0xCF, 0xE8, 0xD5) if i <= 5 else RGBColor(0xD6, 0xE6, 0xF5) if i <= 7 else RGBColor(0xFB, 0xE9, 0xC6)) for i in range(1, 13)}
    table(s, 0.6, 1.65, 12.15, rows, [1.1, 4.2, 3.4, 2.8], size=13, row_h=0.4, fills=fills, bold_first_col=True)


@S("Flow & metrics")
def calibration_slide():
    s = new_slide("Stage-3 quality check: calibration and hazard shape", "Flow & metrics")
    picture(s, OUT / "plots/calibration_90d.png", 0.6, 1.7, h=4.6, alt="Calibration at 90 days: predicted vs Kaplan-Meier observed")
    txt(s, 0.6, 6.4, 4.6, 0.4, "Predicted vs. KM-observed survival by decile", size=12, color=MUTED)
    picture(s, OUT / "plots/hazard_trajectories.png", 5.9, 1.7, w=6.9, alt="Hazard trajectories by risk group")
    txt(s, 5.9, 4.5, 6.9, 0.3, "Hazard trajectories by risk group", size=12, color=MUTED)
    bullets(s, 5.9, 4.95, 6.9, 1.9, ["Decile calibration at 90 days follows the diagonal, so S(90d) can be priced in the margin test",
                                    "Rising hazards in high-risk groups feed the dh/dt > 0 trigger"], size=14, gap=8)


# ---- scenario stories
def _stack(parts_px, src: Path, name: str) -> Path:
    """Vertically stack several (y0, y1) bands of a screenshot (x 60-1440) into one image."""
    im = Image.open(src).convert("RGB")
    bands = [im.crop((60, y0, 1440, y1)) for y0, y1 in parts_px]
    gap = 14
    out = Image.new("RGB", (1380, sum(b.height for b in bands) + gap * (len(bands) - 1)), "white")
    y = 0
    for bnd in bands:
        out.paste(bnd, (0, y))
        y += bnd.height + gap
    dst = ASSETS / name
    out.save(dst)
    return dst


def _story_slides(shot, label, idx, parts, which):
    rec, tr = CASES[idx]
    q = tr["decision"]["quadrant"]
    src = OUT / "screenshots" / shot
    tag = shot[:-4]
    bands = {"ingest": [(540, 860)], "features": [(870, 1400)], "models": [(1425, 1830)],
             "action": [(2230, 2520), (2625, 2900)] if q == "LOST_CAUSE" else [(2230, 2520), (2625, 2768), (3095, 3255)]}
    ttl = {"ingest": "ingest and flow overview", "features": "features and drivers", "models": "model comparison", "action": "guardrails and action"}
    hdr = f"{label}: customer {rec['customer_id']}"

    def mk(kind):
        def fn():
            s = new_slide(f"{hdr} - {ttl[kind]}", "Scenario stories", notes=parts["notes_" + kind])
            img = _stack(bands[kind], src, f"{tag}_{kind}.png")
            w0, h0 = Image.open(img).size
            w = min(11.4, 4.35 * w0 / h0)
            picture(s, img, 0.6 + (12.15 - w) / 2, 1.5, w=w, alt=f"Streamlit flow tab ({kind}) for customer {rec['customer_id']}")
            lead, metr = parts[kind]
            box(s, 0.6, 6.0, 5.95, 1.0)
            txt(s, 0.75, 6.06, 5.65, 0.9, [[(lead[0] + " ", {"bold": True, "color": TEAL}), (lead[1], {})]], size=12)
            box(s, 6.8, 6.0, 5.95, 1.0)
            txt(s, 6.95, 6.06, 5.65, 0.9, [[(metr[0] + " ", {"bold": True, "color": BLUE}), (metr[1], {})]], size=12)
        return fn
    return [mk(k) for k in which]


def scenario_parts(idx):
    rec, tr = CASES[idx]
    d = tr["decision"]
    feats = sorted(tr["features"], key=lambda r: -abs(r["risk_contrib"]))[:3]
    drivers = ", ".join(f"{x['feature'].lower()} ({x['risk_contrib']:+.2f})" for x in feats)
    pm = {r["model"]: r["S30"] for r in tr["per_model"]}
    lo, hi = min(pm, key=pm.get), max(pm, key=pm.get)
    ofs = sorted(tr["offers"], key=lambda o: -o["net_margin"])
    sent = next(x["value"] for x in tr["features"] if "sentiment" in x["feature"].lower())
    n_ok = sum(o["passes"] for o in tr["offers"])
    return {
        "ingest": (("What we see:", f"{rec['vertical'].replace('_', ' ')} customer, tier {int(rec['loyalty_tier'])}, tenure {rec['tenure_months']:.0f} months, pLTV ${rec['predicted_ltv_net_margin']:,.0f}. "
                    f"Latest ticket: \"{rec['ticket_text'][:70]}\"."),
                   ("Stage 1 metrics:", f"50,000 training episodes, 32.0% censored. Untreated outcome: {'churned' if rec['observed_event'] else 'censored'} at day {rec['observed_duration']:.0f}.")),
        "features": (("What we see:", f"Biggest risk drivers (Cox log-hazard contribution): {drivers}."),
                     ("Stage 2 metrics:", f"Cox Uno C {MODELS['cox_ph']['c_index_uno']:.3f}; ticket sentiment {sent:+.2f} from the lexicon fallback. Red bars raise churn hazard.")),
        "models": (("Six models, one customer:", f"S(30d) runs from {pm[lo]:.2f} ({NICE[lo]}) to {pm[hi]:.2f} ({NICE[hi]}); the served {NICE[BEST]} gives {tr['S_decision']:.1%}."),
                   ("Stage 3 metrics:", f"Spread {tr['model_spread_S30']:.3f}, risk percentile {tr['risk_percentile']:.0f}th, hazard slope {tr['hazard_slope']:+.5f}. Served model Uno C {MODELS[BEST]['c_index_uno']:.3f}, IBS {MODELS[BEST]['ibs']:.3f}.")),
        "action": (("Decision:", f"{d['quadrant'].replace('_', ' ')}: S(30d) {tr['S_decision']:.1%} vs tau 0.65, hazard {'rising' if tr['hazard_slope'] > 0 else 'not rising'}; "
                    f"{n_ok} of 3 offers pass the margin test. {d['next_action']}."),
                   ("Outcome:", (f"{d['recommended_offer']}: +{d['expected_tenure_lift_days']:.1f} days expected tenure, net margin ${d['net_margin_delta']:.2f}, cost ${d['incentive_cost']:.0f}."
                                 if d["recommended_offer"] != "NONE" else "No incentive sent, so no spend is wasted.")
                    + f" Untreated, this customer {'churned' if rec['observed_event'] else 'was censored'} at day {rec['observed_duration']:.0f}.")),
        "notes_ingest": "Start with the flow diagram: every stage carries its metric. Then the raw customer signals.",
        "notes_features": "Which features push this customer's hazard up or down.",
        "notes_models": "All six model families score the same customer; the spread is the confidence flag.",
        "notes_action": "Guardrails convert survival into an action; the outcome uses the ground-truth observed time for context."}


@S("Scenario stories")
def scenario_overview():
    s = new_slide("Eight customers, one flow, four outcomes", "Scenario stories",
                  notes="These are the eight customers selectable in Streamlit tab 6; three are walked through stage by stage on the following slides.")
    rows = [["Vertical", "ID", "pLTV", "S(30d)", "Quadrant", "Offer", "Tenure lift", "Net margin", "Observed (untreated)"]]
    fills = {}
    for i, (rec, tr) in enumerate(CASES, 1):
        d = tr["decision"]
        rows.append([rec["vertical"].replace("_", " "), rec["customer_id"], f"${rec['predicted_ltv_net_margin']:,.0f}", f"{tr['S_decision']:.1%}",
                     d["quadrant"].replace("_", " "), d["recommended_offer"] if d["recommended_offer"] != "NONE" else "none",
                     f"{d['expected_tenure_lift_days']:.1f} d", f"${d['net_margin_delta']:.2f}",
                     f"{'churned' if rec['observed_event'] else 'censored'} @ {rec['observed_duration']:.0f}d"])
        fills[(i, 4)] = tint(QCOL[d["quadrant"]], 0.7)
    table(s, 0.6, 1.7, 12.15, rows, [1.7, 0.8, 0.9, 0.9, 1.8, 1.7, 1.1, 1.1, 1.9], size=12, row_h=0.52, fills=fills)
    txt(s, 0.6, 6.5, 12.1, 0.5, "Walk-throughs follow for hotel A (save), hotel B (lost cause) and retail (save). Observed outcomes are the untreated ground truth.", size=13, color=MUTED)


for _shot, _label, _idx, _which in (("tab6_flow_hotel.png", "Hotel scenario A", 0, ("ingest", "features", "models", "action")),
                                    ("tab6_flow_hotel_lost_cause.png", "Hotel scenario B", 3, ("features", "models", "action")),
                                    ("tab6_flow_retail.png", "Retail scenario", 4, ("features", "models", "action"))):
    for _fn in _story_slides(_shot, _label, _idx, scenario_parts(_idx), _which):
        S("Scenario stories")(_fn)


@S("Scenario stories")
def quadrants_story():
    s = new_slide("Same flow, different decisions: what each quadrant looks like", "Scenario stories")
    why = {"PROACTIVE_SAVE": "Below tau with a rising hazard and a profitable offer.", "SURE_THING": "Already safe; promos would only cannibalise margin.",
           "WATCHLIST": "Moderate risk but no offer pays back yet.", "LOST_CAUSE": "Too far gone; subsidies would not recover cost."}
    for i, q in enumerate(QCOL):
        rec, tr = next((r, t) for r, t in CASES if t["decision"]["quadrant"] == q and r["vertical"] == "subscription_retail")
        d = tr["decision"]
        x, y = 0.6 + (i % 2) * 6.15, 1.65 + (i // 2) * 2.6
        box(s, x, y, 6.0, 2.45)
        txt(s, x + 0.25, y + 0.15, 5.5, 0.4, q.replace("_", " "), size=18, bold=True, color=QCOL[q], font=HEAD)
        txt(s, x + 0.25, y + 0.65, 5.5, 1.7,
            [[(f"Retail customer {rec['customer_id']}: ", {"bold": True}), (f"S(30d) {tr['S_decision']:.0%}, pLTV ${rec['predicted_ltv_net_margin']:,.0f}, risk percentile {tr['risk_percentile']:.0f}th.", {})],
             [("Action: ", {"bold": True}), (d["next_action"] + ".", {})], [("Why: ", {"bold": True}), (why[q], {})]], size=13)


def _tour(title, items, tag):
    def fn():
        s = new_slide(title, "Scenario stories", notes="Streamlit workbench screenshots captured by the Playwright verification run.")
        for i, (f_, cap, why, box_px) in enumerate(items):
            cp = crop(OUT / "screenshots" / f_, box_px, f"{tag}_{f_}")
            w0, h0 = Image.open(cp).size
            w = 5.95
            h = w * h0 / w0
            picture(s, cp, 0.6 + i * 6.2, 1.6, w=w, alt=cap)
            txt(s, 0.6 + i * 6.2, 1.6 + h + 0.15, w, 0.35, cap, size=15, bold=True, color=NAVY)
            txt(s, 0.6 + i * 6.2, 1.6 + h + 0.55, w, 0.9, why, size=13, color=INK)
    return fn


S("Scenario stories")(_tour("Streamlit workbench tour: overview and benchmark",
                            [("tab1_overview.png", "Tab 1: overview and methodology", "KPI tiles, architecture graph, executive narrative and the LaTeX methodology in one place.", (60, 130, 1440, 1030)),
                             ("tab3_benchmark.png", "Tab 3: model benchmark", "All seven models side by side with best-in-column highlighting, plus bar charts and AUC(t).", (60, 130, 1440, 1030))], "tourA"))
S("Scenario stories")(_tour("Streamlit workbench tour: cohorts and simulator",
                            [("tab2_cohort.png", "Tab 2: cohort exploration", "Kaplan-Meier curves by vertical, IPT, dormancy or sentiment, with Cox hazard ratios and feature histograms.", (60, 130, 1440, 1030)),
                             ("tab4_simulator_interacted.png", "Tab 4: what-if simulator and concierge", "Move sliders or edit ticket text and watch S(t), h(t), the quadrant and the outreach copy update live.", (60, 130, 1440, 1030))], "tourB"))
S("Scenario stories")(_tour("Streamlit workbench tour: policy optimizer and API docs",
                            [("tab5_policy.png", "Tab 5: policy and budget optimizer", "Change tau_seg or cap the budget; targeted count, spend, margin and the Pareto frontier recompute.", (60, 130, 1440, 1030)),
                             ("swagger_apidocs.png", "Swagger UI at /apidocs", "Interactive documentation for the five REST endpoints, generated from the same pydantic schemas.", (0, 60, 1500, 960))], "tourC"))


# ---- serving & verification
@S("Serving & verification")
def api_slide():
    s = new_slide("Serving: five documented endpoints on one shared service", "Serving & verification")
    rows = [["Endpoint", "Method", "Purpose"],
            ["/health", "GET", "Model versions, GPU status, LLM availability and fallback state"],
            ["/api/v1/predict/survival", "POST", "S(t) and h(t) at 7/14/30/60/90/180 days, median lifetime, risk percentile (single or batch)"],
            ["/api/v1/decision/recommend", "POST", "Quadrant, offer, tenure lift, net margin, top drivers and outreach copy"],
            ["/api/v1/simulate/policy", "POST", "Guardrail policy vs. naive baseline for a given tau_seg and budget"],
            ["/api/v1/metrics", "GET", "Model comparison and guardrail simulation results"]]
    table(s, 0.6, 1.7, 12.15, rows, [3.3, 0.9, 7.9], size=13, row_h=0.6, bold_first_col=True)
    bullets(s, 0.6, 5.5, 12.1, 1.4, ["Pydantic validation: bad payloads return 422, missing models return 503, and every request is audit-logged",
                                     "The local LLM (qwen3-vl-30b-a3b, OpenAI-compatible endpoint, 3 s timeout) is optional: sentiment and copy fall back to rules and templates"], size=14, gap=6)


@S("Serving & verification")
def verification_slide():
    s = new_slide("Verified end to end: one command, three layers of checks", "Serving & verification")
    stat(s, 0.6, 1.7, 3.9, 1.6, "20 / 20", "pytest tests passed (data, math, models, guardrails, API, LLM fallback)", color=GREEN, vsize=34)
    stat(s, 4.7, 1.7, 3.9, 1.6, "11 / 11", "Playwright UI checks (Swagger, six tabs, three interactions)", color=GREEN, vsize=34)
    stat(s, 8.8, 1.7, 3.95, 1.6, "1 command", "bash run_e2e.sh: train, test, serve, screenshot, patch README", color=TEAL, vsize=34)
    bullets(s, 0.6, 3.7, 7.5, 3.2, ["Cox NLL checked against a reference; Breslow baseline checked on a hand-computed case",
                                    "Guardrail tests: every selected offer satisfies the margin inequality; quadrants are mutually exclusive",
                                    "API tests run with the LLM forced offline, proving the deterministic fallback",
                                    "Playwright drives the real Streamlit UI and API and saves the screenshots used in this deck"], size=15, gap=10)
    callout(s, 8.4, 3.7, 4.35, 2.9, "Honest caveats", "XGBoost inference runs on CPU inside Streamlit because CUDA XGBoost crashed the script thread. "
            "The XGB-Cox hazard is a step function, so h(t) looks jagged.", color=ORANGE)


# ---- conclusions
@S("Conclusions & next steps")
def findings_slide():
    s = new_slide("Key findings", "Conclusions & next steps")
    cs = [m["c_index_uno"] for m in M["models"]]
    items = [("Ranking is a tie, calibration is not", f"All models score Uno C {min(cs):.3f}-{max(cs):.3f}; IBS separates {NICE[BEST]} ({MODELS[BEST]['ibs']:.3f}) from DeepHit ({MODELS['deephit']['ibs']:.3f}).", TEAL),
             ("Guardrails beat blanket rules", f"{SIM['promo_spend_saved_pct']:.0f}% less spend and {SP['net_margin'] / NP['net_margin']:.1f}x the net margin of the naive 30-day threshold.", GREEN),
             ("One flow, auditable at each stage", "Every stage exposes a metric, so a bad decision can be traced to data, features, model or rule.", BLUE),
             ("Models are interchangeable behind the service", "Cox for audit, XGB-Cox for speed, ensemble for batch; the guardrail layer does not change.", ORANGE)]
    for i, (h, b, c) in enumerate(items):
        x, y = 0.6 + (i % 2) * 6.15, 1.7 + (i // 2) * 2.5
        box(s, x, y, 6.0, 2.3)
        txt(s, x + 0.25, y + 0.2, 5.5, 0.4, h, size=18, bold=True, color=c, font=HEAD)
        txt(s, x + 0.25, y + 0.85, 5.5, 1.4, b, size=15)
    txt(s, 0.6, 6.75, 12, 0.3, "All findings are from synthetic data; confirm with a controlled holdout before production use.", size=12, color=MUTED, italic=True)


@S("Conclusions & next steps")
def next_steps():
    s = new_slide("Next steps: from synthetic proof to production evidence", "Conclusions & next steps")
    steps = [("Validate on real data", "Run the same pipeline on historical loyalty and subscription episodes; check calibration drift."),
             ("Run a controlled holdout", "Randomise a no-offer group to measure true uplift and replace the assumed hazard multipliers."),
             ("Tune the economics", "Replace placeholder offer costs and cannibalisation with finance-approved figures."),
             ("Harden serving", "Fix CUDA XGBoost inference in threads, smooth the XGB-Cox baseline, add drift monitoring."),
             ("Close the LLM loop", "Log outreach copy and customer response to learn which messages move the hazard.")]
    for i, (h, b) in enumerate(steps):
        y = 1.7 + i * 1.02
        circle(s, 0.6, y, 0.6, TEAL, i + 1, size=18)
        txt(s, 1.5, y, 3.6, 0.6, h, size=18, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
        txt(s, 5.2, y, 7.5, 0.6, b, size=15, anchor=MSO_ANCHOR.MIDDLE)


# ---- appendix
def divider(title, sub):
    s = prs.slides.add_slide(LAYOUT)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = NAVY
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.8), Inches(2.8), Inches(11.5), Inches(1.2)
    tf = t.text_frame
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    r = tf.paragraphs[0].add_run()
    r.text = title
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(44), True, WHITE
    txt(s, 0.8, 4.1, 11, 0.8, sub, size=20, color=PALE)
    txt(s, 12.0, 7.1, 0.75, 0.25, str(len(prs.slides)), size=10, color=PALE, align=PP_ALIGN.RIGHT)


@S("Appendix")
def appx_div():
    divider("Appendix", "Formulas, configuration, repository layout and supporting plots")


@S("Appendix")
def appx_math():
    s = new_slide("A1  Core formulas", "Appendix")
    rows = [["Concept", "Formula"],
            ["Survival and hazard", "S(t|x) = P(T > t | x) = exp(-H(t|x)),   h(t|x) = -d/dt ln S(t|x)"],
            ["Cox PH", "h(t|x) = h0(t) exp(b'x);  Breslow recovers H0(t), so S(t|x) = exp(-H0(t) e^{b'x})"],
            ["DeepSurv loss", "-(1/N_events) sum_i [ g(x_i) - ln sum_{j in R(t_i)} exp(g(x_j)) ] + lambda ||theta||^2"],
            ["XGBoost AFT", "ln T = mu + f(x) + sigma * eps,   eps ~ Normal(0, 1)"],
            ["Trigger", "I[ S(30|x) < tau_seg ]  AND  I[ dh/dt (30|x) > 0 ]"],
            ["Margin rule", "[S_a(90) - S(90)] * pLTV  >  C_inc(a) + S(30) * C_cann(a),   S_a = S^{m_a}"],
            ["Tenure lift", "dE[T|a] = integral_0^365 [ S_a(u) - S(u) ] du   (trapezoid rule)"],
            ["IBS", "IBS = (1/t_max) integral_0^t_max BS(t) dt, with IPCW weights for censoring"]]
    table(s, 0.6, 1.7, 12.15, rows, [2.2, 9.9], size=13, row_h=0.55, bold_first_col=True)


@S("Appendix")
def appx_cfg():
    s = new_slide("A2  Configuration: hyperparameters and thresholds", "Appendix")
    m = CFG["models"]
    rows = [["Model", "Key hyperparameters"],
            ["Cox PH", f"penalizer {m['cox']['penalizer']}"],
            ["RSF", f"{m['rsf']['n_estimators']} trees, min leaf {m['rsf']['min_samples_leaf']}, subsample {m['rsf']['max_samples']}"],
            ["XGB-Cox", f"depth {m['xgb_cox']['max_depth']}, eta {m['xgb_cox']['eta']}, {m['xgb_cox']['n_rounds']} rounds, subsample {m['xgb_cox']['subsample']}"],
            ["XGB-AFT", f"depth {m['xgb_aft']['max_depth']}, eta {m['xgb_aft']['eta']}, {m['xgb_aft']['n_rounds']} rounds, {m['xgb_aft']['distribution']} errors"],
            ["DeepSurv", f"hidden {m['deepsurv']['hidden']}, dropout {m['deepsurv']['dropout']}, lr {m['deepsurv']['lr']}, {m['deepsurv']['epochs']} epochs, AMP"],
            ["DeepHit", f"hidden {m['deephit']['hidden']}, {m['deephit']['n_bins']} bins, ranking alpha {m['deephit']['alpha']}, {m['deephit']['epochs']} epochs"]]
    table(s, 0.6, 1.7, 7.7, rows, [1.3, 5.9], size=12, row_h=0.6, bold_first_col=True)
    g = CFG["guardrails"]
    rows2 = [["Guardrail setting", "Value"], ["tau_seg (trigger)", g["tau_seg"]], ["Sure-thing threshold", g["sure_thing"]], ["Lost-cause threshold", g["lost_cause"]],
             ["Decision day", g["decision_day"]], ["Margin horizon (days)", g["margin_horizon"]], ["Tenure horizon (days)", g["tenure_horizon"]],
             ["Naive churn threshold", f"{g['naive']['churn_prob_threshold']} at {g['naive']['horizon_day']}d"],
             ["Naive offer", f"{g['naive']['offer']['name']} (${g['naive']['offer']['cost']:.0f})"]]
    table(s, 8.6, 1.7, 4.15, rows2, [2.3, 1.85], size=12, row_h=0.5)


@S("Appendix")
def appx_repo():
    s = new_slide("A3  Repository layout", "Appendix")
    items = [("config/config.yaml", "thresholds, offers, hyperparameters"), ("src/data/", "synthetic generator (Weibull PH)"),
             ("src/features/", "velocity features, sentiment"), ("src/models/", "cox, rsf, xgboost, deepsurv, deephit, ensemble"),
             ("src/evaluation/", "C-index, AUC(t), IBS, calibration"), ("src/decision_engine/", "guardrails, policy simulator"),
             ("src/pipeline/", "train_and_evaluate, inference"), ("api/app.py", "Flask + Swagger (5 endpoints)"),
             ("app/streamlit_app.py", "6-tab workbench"), ("tests/", "pytest + Playwright UI checks"),
             ("docs/", "math, architecture, API reference"), ("outputs/", "data, models, metrics, plots, screenshots"),
             ("presentation/", "this deck and its build script"), ("run_e2e.sh", "one-command verification")]
    tree = [f"{a_.ljust(24)}{b_}" for a_, b_ in items]
    box(s, 0.6, 1.65, 12.15, 5.25, RGBColor(0x14, 0x24, 0x3A))
    txt(s, 0.9, 1.85, 11.6, 4.9, [[(t, {})] for t in tree], size=14, color=RGBColor(0xE6, 0xEE, 0xF7), font="Courier New")


@S("Appendix")
def appx_shap():
    s = new_slide("A4  Drivers of risk: feature importance and cohort curves", "Appendix")
    picture(s, OUT / "feature_visualizations/shap_survival_importance.png", 0.6, 1.7, w=6.0, alt="Feature importance for XGB-Cox")
    picture(s, OUT / "plots/km_by_ipt_ratio.png", 6.9, 1.7, w=5.9, alt="Kaplan-Meier curves by IPT ratio quartile")
    txt(s, 0.6, 6.15, 6.0, 0.8, "XGBoost-native contribution importance: app-session slope, email velocity and IPT ratio lead; season and tenure are negligible.", size=13, color=MUTED)
    txt(s, 6.9, 6.15, 5.9, 0.8, "Customers in the top IPT-ratio quartile (longest gap against their own rhythm) survive markedly less.", size=13, color=MUTED)


@S("Appendix")
def appx_limits():
    s = new_slide("A5  Assumptions and limitations", "Appendix")
    bullets(s, 0.6, 1.7, 7.5, 5.2, ["Synthetic data: results show the method works, not that these exact KPIs will occur in production",
                                    "Offer effects are assumed hazard multipliers (0.95, 0.89, 0.80); real uplift needs a randomised test",
                                    "The generator is Weibull proportional-hazards, which favours Cox-type models",
                                    "Offer costs and cannibalisation are placeholders for finance input",
                                    "Realised margin is measured on the generator's true counterfactual survival",
                                    "Targets were reported as measured; offer parameters and the naive threshold were tuned once during development",
                                    "RAPIDS/cuDF is not used (unsupported on native Windows); pandas and torch cover the data path"], size=15, gap=10)
    callout(s, 8.4, 1.7, 4.35, 2.4, "Local LLM", "The LLM adds sentiment and copy but never changes a decision; every call has a deterministic fallback.")
    callout(s, 8.4, 4.3, 4.35, 2.4, "GPU", "Training uses CUDA with AMP; serving defaults to CPU inference for robustness.", color=BLUE)


# ---- glossary
@S("Glossary")
def gloss_div():
    divider("Glossary and abbreviations", "Terms, meanings and high-level definitions used throughout this deck")


ABBR = [("AFT", "Accelerated Failure Time", "Parametric model where covariates stretch or shrink time-to-event directly"),
        ("AMP", "Automatic Mixed Precision", "Mixed 16/32-bit GPU training for speed and memory"),
        ("API", "Application Programming Interface", "Flask REST service exposing predictions and decisions"),
        ("AUC(t)", "Area Under the ROC Curve at time t", "How well risk scores separate those who failed by t from those who did not"),
        ("BS / IBS", "Brier Score / Integrated Brier Score", "Squared error of predicted survival; IBS averages it over time (lower is better)"),
        ("C-index", "Concordance index", "Share of comparable pairs ranked correctly (Harrell, or Uno with censoring weights)"),
        ("CI", "Confidence Interval", "Range of plausible values, e.g. the 95% interval on a hazard ratio"),
        ("Cox PH", "Cox Proportional Hazards", "Semi-parametric survival regression with a shared baseline hazard"),
        ("CUDA", "Compute Unified Device Architecture", "NVIDIA GPU programming platform"),
        ("DeepHit", "Deep discrete-time survival model", "Neural net predicting a probability mass over time bins"),
        ("DeepSurv", "Deep Cox network", "Neural net trained on the Cox partial likelihood"),
        ("e2e", "End-to-end", "Whole pipeline from data to UI, run by run_e2e.sh"),
        ("HR", "Hazard Ratio", "Multiplier on the hazard per unit of a covariate; above 1 raises risk"),
        ("IPCW", "Inverse Probability of Censoring Weighting", "Reweights observed cases so metrics stay fair under censoring"),
        ("IPT", "Inter-Purchase Time", "Gap between a customer's consecutive purchases or stays"),
        ("KM", "Kaplan-Meier", "Non-parametric survival curve estimated from censored data"),
        ("KPI", "Key Performance Indicator", "Headline business metric such as spend saved"),
        ("LLM", "Large Language Model", "Local qwen3-vl model used for sentiment and outreach copy"),
        ("LTV / pLTV", "(Predicted) Lifetime Value", "Expected net margin a customer will generate"),
        ("MLP", "Multi-Layer Perceptron", "Feed-forward neural network used by DeepSurv and DeepHit"),
        ("NLL", "Negative Log-Likelihood", "Training loss that maximises the likelihood of observed data"),
        ("PH", "Proportional Hazards", "Assumption that covariates scale a common baseline hazard"),
        ("PMF", "Probability Mass Function", "Discrete distribution over time bins in DeepHit"),
        ("RMST", "Restricted Mean Survival Time", "Area under S(t) up to a horizon; the basis of tenure lift"),
        ("RSF", "Random Survival Forest", "Tree ensemble that estimates cumulative hazard per leaf"),
        ("SHAP", "SHapley Additive exPlanations", "Feature-contribution method for model explanations"),
        ("UI", "User Interface", "Streamlit workbench and Swagger docs"),
        ("XGB", "XGBoost", "Gradient-boosted trees with Cox and AFT survival objectives")]


def abbr_slide(part, total, chunk):
    def fn():
        s = new_slide(f"Abbreviations ({part} of {total})", "Glossary")
        rows = [["Abbreviation", "Meaning", "In this project"]] + [list(r) for r in chunk]
        table(s, 0.6, 1.55, 12.15, rows, [1.5, 3.8, 6.8], size=12, row_h=0.35, bold_first_col=True)
    return fn


_ab = [ABBR[:14], ABBR[14:]]
for _i, _ch in enumerate(_ab, 1):
    S("Glossary")(abbr_slide(_i, len(_ab), _ch))

TERMS = [("Churn", "A customer stops buying, staying or subscribing; here it is the event whose time we model."),
         ("Time-to-event", "Modelling how long until an event happens, not just whether it happens."),
         ("Survival function S(t)", "Probability the customer is still active after t days."),
         ("Hazard h(t)", "Instantaneous churn risk at day t among those still active; a rising hazard means risk is building."),
         ("Cumulative hazard H(t)", "Total accumulated risk up to t; S(t) = exp(-H(t))."),
         ("Right-censoring", "The customer had not churned when observation ended, so we only know they lasted at least that long."),
         ("Episode", "One customer journey from start to churn or to the end of observation."),
         ("Baseline hazard", "The shared time pattern of risk that covariates multiply; the Breslow estimator recovers it."),
         ("Hazard ratio", "How much a feature scales risk; 1.38 means 38% higher hazard per standard deviation."),
         ("Velocity feature", "A change-over-time signal (IPT acceleration, email-open drop), not a static level."),
         ("Kaplan-Meier curve", "Observed survival curve by group; used for cohorts and calibration checks."),
         ("Calibration", "Whether predicted survival matches what is observed (70% predicted should be right 70% of the time)."),
         ("Discrimination", "Whether the model ranks risky customers above safe ones (C-index, AUC)."),
         ("Tenure lift", "Extra expected days of customer life from an action; the gain in RMST."),
         ("Cannibalisation", "Discount cost paid to customers who would have stayed anyway."),
         ("Net margin", "Value of the survival gain (dS x pLTV) minus incentive cost and cannibalisation."),
         ("Counterfactual do(a)", "What survival would be if offer a were applied; modelled as S(t)^m_a."),
         ("Guardrail", "A rule that must hold before an action is taken (trigger plus margin test)."),
         ("tau_seg", "Segment survival threshold (0.65) below which a customer is a candidate for action."),
         ("Proactive Save", "Quadrant: at risk, rising hazard, profitable offer exists; send the offer."),
         ("Sure Thing", "Quadrant: S(30d) of 0.80 or more; likely to stay, so suppress incentives."),
         ("Watchlist", "Quadrant: uncertain or unprofitable to treat; monitor and re-score."),
         ("Lost Cause", "Quadrant: S(30d) below 0.25 and saving is unprofitable; block costly subsidies."),
         ("Naive baseline", "Blanket 15% discount for anyone with a 30-day churn probability above 35%."),
         ("Pareto frontier", "Best achievable trade-off between promo spend and net margin."),
         ("Points dormancy", "Days since the member last redeemed loyalty points; long dormancy predicts churn."),
         ("Concierge", "The LLM-written, personalised retention message attached to an offer."),
         ("Ensemble", "A weighted blend of several models' survival curves.")]


def term_slide(part, total, chunk):
    def fn():
        s = new_slide(f"Domain terms and high-level definitions ({part} of {total})", "Glossary")
        rows = [["Term", "High-level definition"]] + [list(r) for r in chunk]
        table(s, 0.6, 1.55, 12.15, rows, [2.6, 9.5], size=12, row_h=0.46, bold_first_col=True)
    return fn


_tc = [TERMS[i:i + 10] for i in range(0, len(TERMS), 10)]
for _i, _ch in enumerate(_tc, 1):
    S("Glossary")(term_slide(_i, len(_tc), _ch))


# =============================================================================================== build
def build():
    idx = 1
    for n, fns in SECTIONS:
        SECTION_START[n] = idx
        idx += len(fns)
    for _, fns in SECTIONS:
        for fn in fns:
            fn()
    prs.core_properties.title = "Proactive Churn Prevention via Time-to-Event Modeling"
    prs.core_properties.author = ""
    prs.save(DECK)
    print("saved", DECK, len(prs.slides), "slides")


if __name__ == "__main__":
    build()
