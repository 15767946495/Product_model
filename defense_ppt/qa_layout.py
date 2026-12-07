"""Estimate text overflow / out-of-bounds for the built deck (no renderer available)."""
import math, sys
from pptx import Presentation
from pptx.util import Emu

EMU = 914400.0
SW, SH = 13.333, 7.5


def text_w(ch, pt):
    o = ord(ch)
    if o < 128:
        return 0.52 * pt / 72.0
    if ch in "，。、；：（）「」【】％":
        return 1.0 * pt / 72.0
    return 1.0 * pt / 72.0


def est(tf, width_in):
    total = 0.0
    for p in tf.paragraphs:
        txt = "".join(r.text for r in p.runs)
        if not txt.strip():
            continue
        sizes = [r.font.size.pt for r in p.runs if r.font.size]
        pt = max(sizes) if sizes else 16
        wsum = sum(text_w(c, pt) for c in txt)
        lines = max(1, math.ceil(wsum / max(width_in, 0.2)))
        ls = p.line_spacing or 1.2
        total += lines * pt * ls * 1.22 / 72.0
        total += ((p.space_before.pt if p.space_before else 0) +
                  (p.space_after.pt if p.space_after else 0)) / 72.0
    return total


prs = Presentation(sys.argv[1] if len(sys.argv) > 1 else "PAF-Net_硕士学位论文答辩.pptx")
warn = 0
for i, s in enumerate(prs.slides, 1):
    boxes = []
    for sh in s.shapes:
        x, y = sh.left / EMU, sh.top / EMU
        w, h = sh.width / EMU, sh.height / EMU
        if x < -0.01 or y < -0.01 or x + w > SW + 0.01 or y + h > SH + 0.01:
            print(f"  [OOB] s{i:02d} {sh.shape_type} at ({x:.2f},{y:.2f}) {w:.2f}x{h:.2f}")
            warn += 1
        if not sh.has_text_frame:
            continue
        tf = sh.text_frame
        if not tf.text.strip():
            continue
        m = (tf.margin_left or 0) / EMU + (tf.margin_right or 0) / EMU
        avail_w = w - m
        need = est(tf, avail_w)
        boxes.append((y, y + h, need, tf.text.strip()[:40].replace("\n", " ")))
        if need > h + 0.06:
            print(f"  [TALL] s{i:02d} h={h:.2f} need={need:.2f} @({x:.2f},{y:.2f}) "
                  f"w={w:.2f} :: {tf.text.strip()[:46]!r}")
            warn += 1
    boxes.sort()
    # pairwise overlap among shapes that carry text, plus text vs pictures
    painted = []
    for sh in s.shapes:
        x, y = sh.left / EMU, sh.top / EMU
        w, h = sh.width / EMU, sh.height / EMU
        if sh.has_text_frame and sh.text_frame.text.strip():
            m = (sh.text_frame.margin_left or 0) / EMU + (sh.text_frame.margin_right or 0) / EMU
            painted.append((x + 0.02, y, x + w - 0.02, y + est(sh.text_frame, w - m),
                            sh.text_frame.text.strip()[:34].replace("\n", " ")))
        elif sh.shape_type == 13:  # picture
            painted.append((x, y, x + w, y + h, "PICTURE"))
    for a in range(len(painted)):
        for b in range(a + 1, len(painted)):
            a0, b0, a1, b1, ta = painted[a]
            c0, d0, c1, d1, tb = painted[b]
            ox = min(a1, c1) - max(a0, c0)
            oy = min(b1, d1) - max(b0, d0)
            if ox > 0.05 and oy > 0.04 and "PICTURE" in (ta, tb):
                print(f"  [HIT ] s{i:02d} {ta!r} x {tb!r}  ox={ox:.2f} oy={oy:.2f}")
                warn += 1
print(f"\nslides={len(prs.slides._sldIdLst)}  warnings={warn}")
