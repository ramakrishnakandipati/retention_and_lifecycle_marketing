"""python-pptx helper layer for the Win-Back / NBA deck: theme, text, cards, tables, native charts, flow diagrams, formula images."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)

# palette: dark navy dominates title/section slides; the project's dataviz hues carry policy identity
NAVY, INK, GREY, MUTED, LINE, LIGHT, WHITE = "0B1F3A", "1B2433", "5B6678", "8791A3", "D5DCE8", "EEF3FB", "FFFFFF"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN, RED = "257DE0", "F47230", "00B894", "F2A600", "6A4CE2", "008A17", "D1495B"
SOFT_GREEN, SOFT_RED, SOFT_AMBER = "E3F5EA", "FBE6E9", "FFF1DA"
FONT = "Calibri"
W, H = 13.333, 7.5
DECK_NAME = "Dynamic Win-Back & Next-Best-Action"

POL_COLOR = {"No-Touch (Holdout only)": "9A9A9A", "Batch-and-Blast": ORANGE, "Rule-Based Heuristic": YELLOW, "Linear-TS (GPU)": BLUE,
             "Neural-TS (GPU)": VIOLET, "Offline CQL (GPU)": AQUA, "Random (guardrailed)": "C4C4C4", "Myopic Oracle (upper bound)": GREEN}
SHORT = {"No-Touch (Holdout only)": "No-Touch", "Batch-and-Blast": "Batch-and-Blast", "Rule-Based Heuristic": "Heuristic", "Linear-TS (GPU)": "Linear-TS",
         "Neural-TS (GPU)": "Neural-TS", "Offline CQL (GPU)": "CQL", "Random (guardrailed)": "Random", "Myopic Oracle (upper bound)": "Oracle",
         "Logging policy (pi_0)": "Logging π₀"}


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    return prs


def _run(p: Any, text: str, size: float, color: str = INK, bold: bool = False, italic: bool = False) -> Any:
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = rgb(color)
    return r


def trunc(s: Any, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def text(slide: Any, s: str | list[str], x: float, y: float, w: float, h: float, size: float = 14, color: str = INK, bold: bool = False,
         align: Any = PP_ALIGN.LEFT, anchor: Any = MSO_ANCHOR.TOP, italic: bool = False, name: str | None = None) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, ln in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _run(p, ln, size, color, bold, italic)
    return tb


def bullets(slide: Any, items: Sequence[Any], x: float, y: float, w: float, h: float, size: float = 14, color: str = INK, gap: float = 5) -> Any:
    """items: str, (bold_lead, rest) or '- sub-bullet'."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = isinstance(it, str) and it.startswith("- ")
        lead, rest = (it if isinstance(it, tuple) else (None, it[2:] if sub else it))
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.42 if sub else 0.22))))
        pPr.set("indent", str(-int(Inches(0.2))))
        bu = etree.SubElement(pPr, ns + "buChar")
        bu.set("char", "–" if sub else "•")
        if lead:
            _run(p, lead + " ", size, color, True)
        _run(p, rest, size - (1 if sub else 0), GREY if sub else color)
    return tb


def rect(slide: Any, x: float, y: float, w: float, h: float, fill: str = LIGHT, line: str | None = None, shape: Any = MSO_SHAPE.RECTANGLE, name: str | None = None) -> Any:
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def card(slide: Any, x: float, y: float, w: float, h: float, title: str, body: str | list[str], fill: str = LIGHT, tsize: float = 14, bsize: float = 12,
         title_color: str = NAVY) -> None:
    rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.04
    text(slide, title, x + 0.15, y + 0.1, w - 0.3, 0.4, tsize, title_color, True)
    text(slide, body, x + 0.15, y + 0.1 + tsize / 40 + 0.22, w - 0.3, h - 0.65, bsize, INK)


def tile(slide: Any, x: float, y: float, w: float, h: float, label: str, value: str, sub: str | None = None, vsize: float = 26, fill: str = LIGHT,
         vcolor: str = NAVY) -> None:
    n = len(str(value))
    if n > 26:
        vsize = min(vsize, 12)
    elif n > 18:
        vsize = min(vsize, 14)
    elif n > 12:
        vsize = min(vsize, 17)
    elif n > 9:
        vsize = min(vsize, 21)
    rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(slide, label, x + 0.12, y + 0.06, w - 0.24, 0.42, 10, GREY)
    text(slide, value, x + 0.12, y + 0.42, w - 0.24, h - 0.5 if not sub else h * 0.45, vsize, vcolor, True, anchor=MSO_ANCHOR.TOP)
    if sub:
        text(slide, sub, x + 0.12, y + h - 0.42, w - 0.24, 0.38, 10, GREY)


def base_slide(prs: Any, title: str, section: str = "", subtitle: str | None = None, num: int | None = None) -> Any:
    s = prs.slides.add_slide(prs.slide_layouts[5])          # Title Only
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.5), Inches(12.33), Inches(0.7)
    tf = t.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    _run(p, title, 26 if len(title) <= 70 else 23, NAVY, True)
    if section:
        text(s, section.upper(), 0.5, 0.22, 9, 0.3, 10, BLUE, True)
    if subtitle:
        text(s, subtitle, 0.5, 1.18, 12.33, 0.7, 13, GREY)
    rect(s, 0.5, H - 0.45, 12.33, 0.01, LINE)
    text(s, DECK_NAME + "  |  End-to-end flow, models and metrics", 0.5, H - 0.42, 8, 0.3, 9, MUTED)
    if num is not None:
        text(s, str(num), W - 1.3, H - 0.42, 0.8, 0.3, 9, MUTED, align=PP_ALIGN.RIGHT)
    return s


def dark_slide(prs: Any, title: str, subtitle: str = "", kicker: str = "", num: int | None = None, body: list[str] | None = None) -> Any:
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY)
    if kicker:
        text(s, kicker.upper(), 0.8, 2.2, 11, 0.4, 13, "7FB2F0", True)
    text(s, title, 0.8, 2.65, 11.6, 1.3, 40, WHITE, True, anchor=MSO_ANCHOR.TOP)
    if subtitle:
        text(s, subtitle, 0.8, 4.0, 11.2, 1.2, 18, "C9D6EA")
    if body:
        text(s, body, 0.8, 5.3, 11.5, 1.2, 14, "9FB3D1")
    if num is not None:
        text(s, str(num), W - 1.3, H - 0.5, 0.8, 0.3, 9, "7F93B3", align=PP_ALIGN.RIGHT)
    return s


def table(slide: Any, data: list[list[Any]], x: float, y: float, w: float, h: float, col_w: Sequence[float] | None = None, size: float = 11,
          header_fill: str = NAVY, first_col_bold: bool = True, zebra: bool = True, aligns: Sequence[str] | None = None,
          fills: dict[tuple[int, int], str] | None = None, bold_cells: set[tuple[int, int]] | None = None, hl_rows: Sequence[int] = (),
          colors: dict[tuple[int, int], str] | None = None, name: str | None = None) -> Any:
    rows, cols = len(data), len(data[0])
    gs = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        gs.name = name
    tbl = gs.table
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / tot)
    rh = Inches(h / rows)
    fills, bold_cells, colors = fills or {}, bold_cells or set(), colors or {}
    for r in range(rows):
        tbl.rows[r].height = rh
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            hdr = r == 0
            al = (aligns[c] if aligns else "l")
            p.alignment = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT, "c": PP_ALIGN.CENTER}[al]
            _run(p, str(data[r][c]), size, colors.get((r, c), WHITE if hdr else INK), hdr or (c == 0 and first_col_bold) or r in hl_rows or (r, c) in bold_cells)
            cell.fill.solid()
            base = header_fill if hdr else ("FFF3E8" if r in hl_rows else (LIGHT if zebra and r % 2 == 0 else WHITE))
            cell.fill.fore_color.rgb = rgb(fills.get((r, c), base))
    return tbl


def bar_chart(slide: Any, cats: Sequence[str], series: dict[str, Sequence[float]], x: float, y: float, w: float, h: float,
              colors: Sequence[str] = (BLUE, ORANGE, AQUA), point_colors: Sequence[str] | None = None, horizontal: bool = False, fmt: str = "0.00",
              legend: bool = True, size: float = 10, title: str | None = None, vmin: float | None = None, vmax: float | None = None) -> Any:
    cd = CategoryChartData()
    cd.categories = list(cats)
    for n, v in series.items():
        cd.add_series(n, list(v))
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.font.color.rgb = rgb(GREY)
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb = Pt(size + 2), True, rgb(NAVY)
    pl = ch.plots[0]
    pl.gap_width = 55
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.font.size = Pt(size - 1)
    pl.data_labels.font.color.rgb = rgb(INK)
    for i, s in enumerate(pl.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
        s.invert_if_negative = False
        if point_colors and len(series) == 1:
            for j, c in enumerate(point_colors):
                pt = s.points[j]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = rgb(c)
                dpt = s._element.xpath("c:dPt[c:idx/@val='%d']" % j)[0]
                cns = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
                if dpt.find(cns + "invertIfNegative") is None:
                    inv = etree.Element(cns + "invertIfNegative")
                    inv.set("val", "0")
                    dpt.find(cns + "idx").addnext(inv)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size - 1)
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ch.category_axis.tick_labels.font.size = Pt(size - 1)
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    ch.category_axis.format.line.color.rgb = rgb(LINE)
    if horizontal:
        ch.category_axis.reverse_order = True
    return ch


def formula(latex: str, size: int = 17, color: str = "#0B1F3A") -> Path:
    f = ASSETS / f"f_{hashlib.md5((latex + str(size)).encode()).hexdigest()[:10]}.png"
    if not f.exists():
        fig = plt.figure(figsize=(10, 1))
        fig.text(0.0, 0.5, f"${latex}$", fontsize=size, color=color, va="center")
        fig.savefig(f, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
        plt.close(fig)
    return f


def formula_img(slide: Any, latex: str, x: float, y: float, max_w: float, size: int = 17, max_h: float = 0.8) -> Any:
    from PIL import Image
    p = formula(latex, size)
    iw, ih = Image.open(p).size
    sc = min(max_w / (iw / 220), max_h / (ih / 220), 1.6)
    return slide.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(iw / 220 * sc), Inches(ih / 220 * sc))


def picture_fit(slide: Any, path: Path | str, x: float, y: float, max_w: float, max_h: float, crop_box: tuple[int, int, int, int] | None = None,
                frame: bool = True) -> Any:
    from PIL import Image
    im = Image.open(path)
    if crop_box:
        l, t, r, b = crop_box
        im = im.crop((l, t, min(r, im.size[0]), min(b, im.size[1])))
        tmp = ASSETS / f"crop_{hashlib.md5((str(path) + str(crop_box)).encode()).hexdigest()[:8]}.png"
        im.save(tmp)
        path = tmp
    iw, ih = im.size
    sc = min(max_w / iw, max_h / ih)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(iw * sc), Inches(ih * sc))
    if frame:
        pic.line.color.rgb = rgb(LINE)
        pic.line.width = Pt(0.75)
    return pic


def notes(slide: Any, s: str) -> None:
    slide.notes_slide.notes_text_frame.text = s


def chip(slide: Any, x: float, y: float, w: float, label: str, fill: str = BLUE, color: str = WHITE, size: float = 10, h: float = 0.3) -> Any:
    r = rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tf = r.text_frame
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, label, size, color, True)
    return r


def arrow(slide: Any, x1: float, y1: float, x2: float, y2: float, color: str = GREY, width: float = 1.75) -> Any:
    c = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd")
    tail.set("type", "triangle")
    return c


def box(slide: Any, x: float, y: float, w: float, h: float, title: str, sub: str = "", fill: str = LIGHT, tcolor: str = NAVY, scolor: str = GREY,
        tsize: float = 13, ssize: float = 10.5, line: str | None = None) -> None:
    rect(slide, x, y, w, h, fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE).adjustments[0] = 0.08
    text(slide, title, x + 0.08, y + 0.06, w - 0.16, 0.34, tsize, tcolor, True, align=PP_ALIGN.CENTER)
    if sub:
        text(slide, sub, x + 0.08, y + 0.42, w - 0.16, h - 0.46, ssize, scolor, align=PP_ALIGN.CENTER)
