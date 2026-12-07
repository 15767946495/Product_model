"""Shared layout helpers for the defence deck (python-pptx)."""
import math
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree

# ---------------------------------------------------------------- palette
INK      = RGBColor(0x1B, 0x27, 0x33)
NAVY     = RGBColor(0x14, 0x30, 0x4A)
BLUE     = RGBColor(0x2A, 0x6F, 0xB0)
BLUE_DK  = RGBColor(0x1D, 0x4E, 0x7C)
BLUE_TINT= RGBColor(0xE9, 0xF0, 0xF7)
GRAY     = RGBColor(0x66, 0x74, 0x82)
GRAY_LT  = RGBColor(0x9A, 0xA5, 0xB1)
RULE     = RGBColor(0xD3, 0xDB, 0xE3)
WARN     = RGBColor(0xA8, 0x3A, 0x2C)
WARN_TINT= RGBColor(0xFA, 0xEE, 0xEB)
WHITE    = RGBColor(0xFF, 0xFF, 0xFF)
PAPER    = RGBColor(0xF6, 0xF8, 0xFA)
PALE     = RGBColor(0x8F, 0xB4, 0xD4)

FONT_EA = "微软雅黑"
FONT_LAT = "Arial"

SW, SH = 13.333, 7.5
ML, MR = 0.78, 0.78
CW = SW - ML - MR          # 11.773
TOP_BODY = 1.95
BOT_FOOT = 7.02


# ---------------------------------------------------------------- text
def _fmt_run(run, size=None, bold=False, color=None, italic=False, sub=False,
             ea=FONT_EA, lat=FONT_LAT):
    f = run.font
    if size is not None:
        f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    if color is not None:
        f.color.rgb = color
    f.name = lat
    rPr = run._r.get_or_add_rPr()
    if sub:
        rPr.set("baseline", "-25000")
    el = rPr.find(qn("a:ea"))
    if el is None:
        el = etree.SubElement(rPr, qn("a:ea"))
    el.set("typeface", ea)


_ORDER = ["lnSpc", "spcBef", "spcAft", "buClrTx", "buClr", "buSzTx", "buSzPct",
          "buSzPts", "buFontTx", "buFont", "buNone", "buAutoNum", "buChar",
          "tabLst", "defRPr", "extLst"]


def set_bullet(p, char="•", color=BLUE, mar_l=0.24, indent=-0.24, size_pct=110):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(mar_l))))
    pPr.set("indent", str(int(Inches(indent))))
    for tag in ("buClrTx", "buClr", "buSzTx", "buSzPct", "buSzPts",
                "buFontTx", "buFont", "buNone", "buAutoNum", "buChar"):
        for e in pPr.findall(qn("a:" + tag)):
            pPr.remove(e)
    idx = 0
    for i, ch in enumerate(pPr):
        if ch.tag.split("}")[-1] in ("lnSpc", "spcBef", "spcAft"):
            idx = i + 1
    fudge = []
    buClr = etree.Element(qn("a:buClr"))
    c = etree.SubElement(buClr, qn("a:srgbClr"))
    c.set("val", str(color))
    buSz = etree.Element(qn("a:buSzPct"))
    buSz.set("val", str(int(size_pct * 1000)))
    buFont = etree.Element(qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buCh = etree.Element(qn("a:buChar"))
    buCh.set("char", char)
    for e in (buClr, buSz, buFont, buCh):
        pPr.insert(idx, e)
        idx += 1


def no_bullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP, margins=(0, 0, 0, 0)):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    l, r, t, b = margins
    tf.margin_left, tf.margin_right = Inches(l), Inches(r)
    tf.margin_top, tf.margin_bottom = Inches(t), Inches(b)
    tf.paragraphs[0].text = ""
    return tf


def para(tf, parts, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         space_before=0, space_after=0, line=1.28, first=False,
         bullet=None, bullet_color=BLUE, **bkw):
    """parts: str or list of (text, dict-overrides)."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line
    if bullet:
        set_bullet(p, char=bullet, color=bullet_color, **bkw)
    else:
        no_bullet(p)
    if isinstance(parts, str):
        parts = [(parts, {})]
    for text, ov in parts:
        r = p.add_run()
        r.text = text
        _fmt_run(r, size=ov.get("size", size), bold=ov.get("bold", bold),
                 color=ov.get("color", color), italic=ov.get("italic", False),
                 sub=ov.get("sub", False))
    return p


def mstr(s, size=14, color=NAVY, bold=True):
    """Parse 'Z_{cy} = log Y_{cy}' into runs with real subscripts."""
    parts, i = [], 0
    while i < len(s):
        j = s.find("_{", i)
        if j < 0:
            parts.append((s[i:], {"size": size, "color": color, "bold": bold}))
            break
        if j > i:
            parts.append((s[i:j], {"size": size, "color": color, "bold": bold}))
        k = s.index("}", j)
        parts.append((s[j + 2:k], {"size": size * 0.62, "color": color,
                                   "bold": bold, "sub": True}))
        i = k + 1
    return parts


# ---------------------------------------------------------------- chrome
def _flat(sh):
    """Kill the theme's fill/line/effect style so no drop shadow is inherited."""
    sh.shadow.inherit = False
    style = sh._element.find(qn("p:style"))
    if style is not None:
        sh._element.remove(style)
    return sh


def hairline(slide, x, y, w, color=RULE, h=0.012):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return _flat(sh)


def band(slide, x, y, w, h, color, rounded=False, adj=0.08):
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = adj
        except Exception:
            pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return _flat(sh)


def header(slide, kicker, title, num=None, total=None):
    tf = textbox(slide, ML, 0.52, CW, 0.28)
    para(tf, kicker, size=10.5, color=BLUE, bold=True, first=True)
    tf2 = textbox(slide, ML, 0.82, CW, 0.62)
    para(tf2, title, size=25, color=NAVY, bold=True, first=True, line=1.0)
    hairline(slide, ML, 1.55, CW)
    hairline(slide, ML, 1.545, 1.05, BLUE, h=0.035)
    if num is not None:
        tf3 = textbox(slide, SW - MR - 1.0, BOT_FOOT, 1.0, 0.22)
        para(tf3, f"{num:02d}" + (f" / {total:02d}" if total else ""), size=9.5,
             color=GRAY_LT, align=PP_ALIGN.RIGHT, first=True)


def footer(slide, note="PAF-Net ｜ 硕士学位论文答辩"):
    tf = textbox(slide, ML, BOT_FOOT, 7.5, 0.22)
    para(tf, note, size=9.5, color=GRAY_LT, first=True)


def caption(slide, text, x=ML, y=6.55, w=CW, size=10.5):
    tf = textbox(slide, x, y, w, 0.55)
    para(tf, text, size=size, color=GRAY, first=True, line=1.15)


def picture(slide, path, x, y, w=None, h=None):
    if w is not None and h is None:
        h = w / _ratio(path)
    elif h is not None and w is None:
        w = h * _ratio(path)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))


def _ratio(path):
    from PIL import Image
    im = Image.open(path)
    return im.size[0] / im.size[1]


# ---------------------------------------------------------------- table
NOSTYLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


def table(slide, x, y, w, rows, col_w, head_h=0.40, row_h=0.40,
          size=13, head_size=11.5, align=None, highlight=None,
          highlight_fill=BLUE_TINT, zebra=True, bold_col0=False):
    """rows[0] is the header. align: list of PP_ALIGN per column."""
    ncol = len(col_w)
    nrow = len(rows)
    total_h = head_h + row_h * (nrow - 1)
    gf = slide.shapes.add_table(nrow, ncol, Inches(x), Inches(y),
                                Inches(w), Inches(total_h))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for e in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(e)
    sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = NOSTYLE

    scale = w / sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Emu(int(Inches(cw * scale)))
    tbl.rows[0].height = Inches(head_h)
    for i in range(1, nrow):
        tbl.rows[i].height = Inches(row_h)

    align = align or [PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * (ncol - 1)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight is not None and i == highlight:
                cell.fill.fore_color.rgb = highlight_fill
            elif zebra and i % 2 == 0:
                cell.fill.fore_color.rgb = PAPER
            else:
                cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = align[j]
            p.line_spacing = 1.0
            if isinstance(val, tuple):
                text, ov = val
            else:
                text, ov = val, {}
            parts = text if isinstance(text, list) else [(str(text), {})]
            for txt, pov in parts:
                r = p.add_run()
                r.text = txt
                base_size = ov.get("size", head_size if i == 0 else size)
                _fmt_run(r,
                         size=pov.get("size", base_size),
                         bold=ov.get("bold", True if i == 0 else
                                     (bold_col0 and j == 0)),
                         color=ov.get("color", WHITE if i == 0 else INK),
                         sub=pov.get("sub", False))
    return gf


def stat(slide, x, y, w, h, value, label, sub=None, accent=BLUE):
    band(slide, x, y, w, h, PAPER, rounded=True, adj=0.10)
    band(slide, x, y, 0.055, h, accent)
    tf = textbox(slide, x + 0.24, y + 0.13, w - 0.38, 0.52)
    para(tf, value, size=27, color=NAVY, bold=True, first=True, line=1.0)
    tf2 = textbox(slide, x + 0.24, y + 0.66, w - 0.38, 0.28)
    para(tf2, label, size=11, color=GRAY, first=True, line=1.1)
    if sub:
        tf3 = textbox(slide, x + 0.24, y + 0.94, w - 0.38, 0.3)
        para(tf3, sub, size=9.5, color=GRAY_LT, first=True, line=1.1)


def card(slide, x, y, w, h, fill=BLUE_TINT, accent=None, accent_h=0.05):
    band(slide, x, y, w, h, fill, rounded=True, adj=0.055)
    if accent:
        band(slide, x, y, w, accent_h, accent)


def note_box(slide, x, y, w, h, text, size=11, fill=PAPER, bar=GRAY,
             color=GRAY):
    band(slide, x, y, w, h, fill)
    band(slide, x, y, 0.05, h, bar)
    tf = textbox(slide, x + 0.22, y + 0.10, w - 0.4, h - 0.16,
                 anchor=MSO_ANCHOR.MIDDLE)
    para(tf, text, size=size, color=color, first=True, line=1.2)
