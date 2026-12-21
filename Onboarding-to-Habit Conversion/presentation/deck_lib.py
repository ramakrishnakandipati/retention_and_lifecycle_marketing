"""Small python-pptx helper layer: theme, text, tiles, tables, charts, formula images."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData, XyChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)

NAVY, BLUE, ORANGE, GREY, LIGHT = "0B1F3A", "2F6FDF", "E8833A", "5B6678", "EEF3FB"
GREEN, RED, WHITE, INK, LINE = "2A9D6F", "D1495B", "FFFFFF", "1B2433", "D5DCE8"
FONT = "Calibri"
W, H = 13.333, 7.5


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    return prs


def _run(p, text, size, color=INK, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = rgb(color)
    return r


def text(slide, s, x, y, w, h, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _run(p, ln, size, color, bold, italic)
    return tb


def bullets(slide, items, x, y, w, h, size=14, color=INK, gap=4):
    """items: str or (bold_lead, rest) tuples; leading '-' => sub-bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = isinstance(it, str) and it.startswith("- ")
        lead, rest = (it if isinstance(it, tuple) else (None, it[2:] if sub else it))
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        lvl = 0.42 if sub else 0.22
        pPr.set("marL", str(int(Inches(lvl))))
        pPr.set("indent", str(-int(Inches(0.2))))
        for tag in ("a:buNone", "a:buChar"):
            for e in pPr.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}" + tag.split(":")[1]):
                pPr.remove(e)
        bu = etree.SubElement(pPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar")
        bu.set("char", "–" if sub else "•")
        if lead:
            _run(p, lead + " ", size, color, True)
        _run(p, rest, size - (1 if sub else 0), color if not sub else GREY)
    return tb


def rect(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def tile(slide, x, y, w, h, label, value, sub=None, accent=BLUE, vsize=26):
    n = len(str(value))
    if n > 12:
        vsize = min(vsize, 14)
    elif n > 9:
        vsize = min(vsize, 18)
    rect(slide, x, y, w, h, LIGHT)
    rect(slide, x, y, 0.07, h, accent)
    text(slide, label, x + 0.15, y + 0.05, w - 0.2, 0.3, 11, GREY)
    text(slide, value, x + 0.15, y + 0.30, w - 0.2, h * 0.5, vsize, NAVY, True)
    if sub:
        text(slide, sub, x + 0.15, y + h - 0.38, w - 0.2, 0.34, 10, GREY)


def base_slide(prs, title, section="", subtitle=None, num=None):
    s = prs.slides.add_slide(prs.slide_layouts[5])          # Title Only
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.42), Inches(12.3), Inches(0.75)
    tf = t.text_frame
    tf.clear()
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    _run(p, title, 28, NAVY, True)
    rect(s, 0, 0, W, 0.12, NAVY)
    if section:
        text(s, section.upper(), 0.5, 0.17, 8, 0.28, 10, BLUE, True)
    if subtitle:
        text(s, subtitle, 0.5, 1.12, 12.3, 0.4, 14, GREY)
    rect(s, 0.5, H - 0.42, 12.33, 0.01, LINE)
    text(s, "Onboarding-to-Habit Conversion  |  Second-Order Activation", 0.5, H - 0.4, 8, 0.3, 9, GREY)
    if num is not None:
        text(s, str(num), W - 1.3, H - 0.4, 0.8, 0.3, 9, GREY, align=PP_ALIGN.RIGHT)
    return s


def table(slide, data, x, y, w, h, col_w=None, size=11, header_fill=NAVY, first_col_bold=True, align_num=True, zebra=True, hl_rows=()):
    rows, cols = len(data), len(data[0])
    gs = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = gs.table
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    tblPr.set("bandRow", "0")
    tblPr.set("firstRow", "0")
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(w * cw / tot)
    rh = Inches(h / rows)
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
            val = str(data[r][c])
            hdr = r == 0
            p.alignment = PP_ALIGN.LEFT
            _run(p, val, size, WHITE if hdr else INK, hdr or (c == 0 and first_col_bold) or r in hl_rows)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header_fill if hdr else ("FFF3E8" if r in hl_rows else (LIGHT if zebra and r % 2 == 0 else WHITE)))
    return tbl


def bar_chart(slide, cats, series: dict, x, y, w, h, colors=(BLUE, ORANGE, GREEN), horizontal=False, fmt="0.000", legend=True,
              vmin=None, vmax=None, size=10, title=None):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series.items():
        cd.add_series(n, v)
    ct = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(ct, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(size + 2)
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
    pl = ch.plots[0]
    pl.gap_width = 60
    pl.has_data_labels = True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.font.size = Pt(size - 1)
    for i, s in enumerate(pl.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(colors[i % len(colors)])
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LINE)
    va.tick_labels.font.size = Pt(size - 1)
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    ch.category_axis.tick_labels.font.size = Pt(size - 1)
    if horizontal:
        ch.category_axis.reverse_order = True
    return ch


def line_xy(slide, series: dict, x, y, w, h, colors=(BLUE, GREY, ORANGE), size=10, title=None, xmin=0, xmax=1, ymin=0, ymax=1):
    cd = XyChartData()
    for n, pts in series.items():
        s = cd.add_series(n)
        for a, b in pts:
            s.add_data_point(a, b)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size, ch.font.name = Pt(size), FONT
    ch.has_legend = True
    ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    if title:
        ch.has_title = True
        ch.chart_title.text_frame.text = title
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(size + 2)
    for i, s in enumerate(ch.plots[0].series):
        s.format.line.color.rgb = rgb(colors[i % len(colors)])
        s.format.line.width = Pt(2)
        s.smooth = False
    for ax, lo, hi in ((ch.value_axis, ymin, ymax), (ch.category_axis, xmin, xmax)):
        ax.minimum_scale, ax.maximum_scale = lo, hi
        if ax.has_major_gridlines:
            ax.major_gridlines.format.line.color.rgb = rgb(LINE)
    return ch


def formula(latex: str, size=17, color="#0B1F3A") -> Path:
    """Render a LaTeX (mathtext) formula to a tight transparent PNG, cached by content hash."""
    f = ASSETS / f"f_{hashlib.md5((latex + str(size)).encode()).hexdigest()[:10]}.png"
    if not f.exists():
        fig = plt.figure(figsize=(8, 1))
        fig.text(0.0, 0.5, f"${latex}$", fontsize=size, color=color, va="center")
        fig.savefig(f, dpi=220, bbox_inches="tight", pad_inches=0.04, transparent=True)
        plt.close(fig)
    return f


def formula_img(slide, latex, x, y, max_w, size=17, max_h=0.8):
    from PIL import Image
    p = formula(latex, size)
    iw, ih = Image.open(p).size
    sc = min(max_w / (iw / 220), max_h / (ih / 220), 1.6)
    return slide.shapes.add_picture(str(p), Inches(x), Inches(y), Inches(iw / 220 * sc), Inches(ih / 220 * sc))


def picture_fit(slide, path, x, y, max_w, max_h, crop_box=None):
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
    pic.line.color.rgb = rgb(LINE)
    pic.line.width = Pt(0.75)
    return pic


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def chip(slide, x, y, w, label, fill=BLUE, color=WHITE, size=10, h=0.3):
    r = rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    tf = r.text_frame
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, label, size, color, True)
    return r


def arrow(slide, x1, y1, x2, y2, color=GREY):
    c = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd")
    tail.set("type", "triangle")
    return c
