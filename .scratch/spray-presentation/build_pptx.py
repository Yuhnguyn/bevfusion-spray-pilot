#!/usr/bin/env python3
"""Dung ban .pptx co CHU THAT (edit duoc) tu content.md — de upload vao Canva.

Khong phai anh chup slide: moi tieu de / bullet / cong thuc la text box that,
nen sua truc tiep duoc trong Canva, PowerPoint, Keynote, Google Slides.
"""
from __future__ import annotations

import pathlib

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = pathlib.Path(__file__).resolve().parent

PAPER = RGBColor(0xFD, 0xFA, 0xF7)
INK = RGBColor(0x18, 0x17, 0x14)
MUTED = RGBColor(0x77, 0x73, 0x6E)
LINE = RGBColor(0xE8, 0xE3, 0xDC)
BLUE = RGBColor(0x5F, 0xB3, 0xCB)
BLUEINK = RGBColor(0x3F, 0x8E, 0xA3)
PALE = RGBColor(0xEA, 0xF6, 0xF8)
RED = RGBColor(0xCF, 0x77, 0x6A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xB9, 0xB2, 0xA9)

SANS = "Helvetica Neue"
MONO = "Menlo"

W, H = 13.333, 7.5
ML, MR = 0.79, 0.79
CW = W - ML - MR          # content width 11.753

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]

_page = [0]


# ---------------------------------------------------------------- primitives
def new_slide(bg=PAPER):
    s = prs.slides.add_slide(BLANK)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = bg
    _page[0] += 1
    return s



def est_lines(txt, width_in, size, spacing=1.35, mono=False):
    """Uoc luong so dong khi wrap — de xep khoi text khong chong nhau."""
    import math

    per_char = size * (0.60 if mono else 0.50) / 72.0
    chars = max(1, int(width_in / per_char))
    lines = 0
    for chunk in str(txt).split("\n"):
        lines += max(1, math.ceil(len(chunk) / chars))
    return lines, lines * size * spacing / 72.0 + 0.06


def text(slide, x, y, w, h, runs, size=14, color=INK, bold=False, font=SANS,
         spacing=1.25, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space_after=0):
    """runs: str hoac list[(str, dict)] cho tung doan."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if space_after:
            p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            body, opts = item
        else:
            body, opts = item, {}
        r = p.add_run()
        r.text = body
        r.font.size = Pt(opts.get("size", size))
        r.font.bold = opts.get("bold", bold)
        r.font.italic = opts.get("italic", False)
        r.font.color.rgb = opts.get("color", color)
        r.font.name = opts.get("font", font)
    return box


def card(slide, x, y, w, h, fill=WHITE, line=LINE, radius=0.10, accent=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = radius / min(w, h) if min(w, h) else 0.1
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    if accent:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                     Inches(0.035), Inches(h))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()
        bar.shadow.inherit = False
    return shp


def header(slide, section):
    text(slide, ML, 0.44, 5.2, 0.24, "BEVFUSION × ROAD SPRAY", size=9.5, bold=True,
         color=INK)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ML - 0.28), Inches(0.50),
                                 Inches(0.20), Inches(0.02))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    bar.shadow.inherit = False
    text(slide, W - MR - 4.4, 0.44, 4.4, 0.24, section.upper(), size=9, color=MUTED,
         align=PP_ALIGN.RIGHT)


def kicker(slide, y, label):
    text(slide, ML, y, CW, 0.24, label.upper(), size=9.5, bold=True, color=BLUEINK)


def title(slide, y, label, size=38):
    text(slide, ML, y, CW, 0.95, label, size=size, bold=True, color=INK, spacing=1.02)


def lead(slide, y, label, w=None, size=13.5):
    text(slide, ML, y, w or 9.6, 0.8, label, size=size, color=MUTED, spacing=1.45)


def footer(slide, label):
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ML), Inches(H - 0.52),
                                  Inches(CW), Inches(0.0075))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()
    line.shadow.inherit = False
    text(slide, ML, H - 0.42, 8.0, 0.22, label, size=8.5, color=MUTED)
    text(slide, W - MR - 1.6, H - 0.42, 1.6, 0.22, f"{_page[0]:02d} / 21", size=8.5,
         color=MUTED, font=MONO, align=PP_ALIGN.RIGHT)


def codechip(slide, y, label, w=None):
    text(slide, ML, y, w or CW, 0.22, label, size=8, color=MUTED, font=MONO)


def formula(slide, x, y, w, lines, size=9.5):
    h = 0.30 + 0.235 * len(lines.split("\n"))
    card(slide, x, y, w, h, fill=PALE, line=None, accent=BLUE)
    text(slide, x + 0.20, y + 0.11, w - 0.32, h - 0.16, lines, size=size,
         color=RGBColor(0x1B, 0x3A, 0x42), font=MONO, spacing=1.55)


def bullets(slide, x, y, w, items, size=11.5, gap=None, color=INK):
    """Ve bullet; tra ve y ngay duoi bullet cuoi."""
    cur = y
    for item in items:
        lines, h = est_lines(item, w - 0.16, size)
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(cur + 0.075),
                                     Inches(0.055), Inches(0.055))
        dot.fill.solid()
        dot.fill.fore_color.rgb = BLUE
        dot.line.fill.background()
        dot.shadow.inherit = False
        text(slide, x + 0.16, cur, w - 0.16, h, item, size=size, color=color, spacing=1.35)
        cur += h + (gap if gap is not None else 0.10)
    return cur


def shade(slide, x, y, w, h, label, size=11, color=MUTED):
    card(slide, x, y, w, h, fill=WHITE)
    text(slide, x + 0.14, y + 0.10, w - 0.28, h - 0.2, label, size=size, color=color,
         spacing=1.4)


# ---------------------------------------------------------------- sketches
def _ground(slide, x, y, w):
    g = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w),
                               Inches(0.012))
    g.fill.solid()
    g.fill.fore_color.rgb = RGBColor(0xD9, 0xD3, 0xCB)
    g.line.fill.background()
    g.shadow.inherit = False


def _car(slide, x, y, w=1.55, h=0.55):
    body = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                  Inches(w), Inches(h))
    body.adjustments[0] = 0.18
    body.fill.solid()
    body.fill.fore_color.rgb = RGBColor(0x28, 0x2D, 0x2D)
    body.line.fill.background()
    body.shadow.inherit = False
    wheel_y = y + h - 0.05
    for cx in (x + 0.30, x + w - 0.30):
        wh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.13), Inches(wheel_y),
                                    Inches(0.26), Inches(0.26))
        wh.fill.solid()
        wh.fill.fore_color.rgb = RGBColor(0x17, 0x19, 0x18)
        wh.line.fill.background()
        wh.shadow.inherit = False


def _dot(slide, cx, cy, d, color=BLUE, alpha=None):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - d / 2), Inches(cy - d / 2),
                               Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = color
    c.line.fill.background()
    c.shadow.inherit = False
    return c


def _arrow(slide, x1, y1, x2, y2, color=GREY, dash=False, width=1.5):
    from pptx.enum.shapes import MSO_CONNECTOR

    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                    Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    if dash:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE

        ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return ln


def sketch(slide, kind, x, y, w, h, label, num):
    card(slide, x, y, w, h, fill=WHITE)
    # ghost number
    text(slide, x + w - 1.5, y + 0.18, 1.3, 1.3, num, size=78, bold=True,
         color=RGBColor(0xEA, 0xF6, 0xF8), align=PP_ALIGN.RIGHT)
    text(slide, x + 0.30, y + h - 0.52, w - 0.6, 0.3, label, size=10, color=MUTED)

    if kind == "wet":
        gy = y + h - 1.05
        _ground(slide, x + 0.4, gy, w - 0.8)
        _car(slide, x + 0.7, gy - 0.70)
        for i in range(3):
            cx = x + 2.6 + i * 1.15
            _dot(slide, cx, gy, 0.16, RED)
            _arrow(slide, x + w - 0.85, y + 0.95, cx, gy - 0.02, BLUE, width=1.2)
    elif kind == "spawn":
        gy = y + h - 1.05
        _ground(slide, x + 0.4, gy, w - 0.8)
        _car(slide, x + w - 2.5, gy - 0.72)
        slab = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 1.15),
                                      Inches(gy - 1.55), Inches(2.55), Inches(1.15))
        slab.adjustments[0] = 0.06
        slab.fill.solid()
        slab.fill.fore_color.rgb = PALE
        slab.line.color.rgb = RGBColor(0x8C, 0xCF, 0xDC)
        slab.line.dash_style = 4
        slab.shadow.inherit = False
        for dx, dy, dd in ((0.45, 0.35, 0.42), (0.95, 0.65, 0.26), (1.45, 0.30, 0.34),
                           (1.90, 0.72, 0.20), (1.15, 0.85, 0.16)):
            _dot(slide, x + 1.15 + dx, gy - 1.55 + dy, dd)
        text(slide, x + 1.15, gy - 1.78, 2.55, 0.22, "spawn slab", size=9,
             color=BLUEINK, font=MONO)
        text(slide, x + 1.15, gy + 0.10, 2.55, 0.22, "L = |v|·Δt", size=9, color=MUTED,
             font=MONO)
    elif kind == "store":
        gy = y + h - 1.20
        _ground(slide, x + 0.4, gy, w - 0.8)
        for i in range(4):
            cx = x + 1.0 + i * 1.05
            _arrow(slide, cx, y + 0.55, cx, y + h - 1.35, LINE, dash=True, width=1.0)
            text(slide, cx - 0.30, y + 0.35, 0.9, 0.2, f"t+{i}", size=8.5, color=MUTED,
                 font=MONO)
            for j, (dd, dy) in enumerate(((0.30, 0.75), (0.18, 1.00), (0.24, 1.25))):
                if j <= i or i == 0:
                    _dot(slide, cx, y + dy, dd, BLUE if i else GREY)
        card(slide, x + 0.55, y + h - 1.15, w - 1.1, 0.62, fill=PALE, line=None)
        text(slide, x + 0.72, y + h - 1.02, w - 1.4, 0.4,
             "dict[(scene, object)] → list[cluster]", size=9, color=BLUEINK, font=MONO)
    elif kind == "motion":
        gy = y + h - 1.15
        _ground(slide, x + 0.4, gy, w - 0.8)
        _dot(slide, x + 1.5, y + 1.55, 0.26)
        _arrow(slide, x + 1.62, y + 1.52, x + 4.4, y + 1.20, BLUE, width=2)
        text(slide, x + 3.55, y + 0.95, 1.6, 0.22, "v_cluster", size=9, color=BLUEINK,
             font=MONO)
        _arrow(slide, x + 1.62, y + 1.50, x + 2.6, y + 0.85, GREY, dash=True)
        text(slide, x + 2.1, y + 0.62, 1.2, 0.22, "v_wind", size=9, color=MUTED, font=MONO)
        _arrow(slide, x + 1.62, y + 1.62, x + 3.0, y + 2.20, RED, dash=True)
        text(slide, x + 3.0, y + 2.24, 1.0, 0.22, "v_air", size=9, color=RED, font=MONO)
        _dot(slide, x + 4.55, y + 1.65, 0.52, PALE)
        text(slide, x + 4.20, y + 2.05, 1.0, 0.22, "sau Δt", size=9, color=MUTED, font=MONO)
    elif kind == "ray":
        gy = y + h - 1.15
        _ground(slide, x + 0.4, gy, w - 0.8)
        _dot(slide, x + w - 0.95, y + 0.65, 0.24, RGBColor(0x28, 0x2D, 0x2D))
        text(slide, x + w - 1.9, y + 0.42, 1.0, 0.22, "LiDAR", size=9, color=MUTED, font=MONO)
        _car(slide, x + 1.9, gy - 0.72)
        for i, cx in enumerate((x + 3.5, x + 4.4, x + 5.3)):
            hit = i == 2
            _arrow(slide, x + w - 0.95, y + 0.78, cx, gy - 0.55, BLUE if hit else GREY,
                   width=1.2)
            _dot(slide, cx, gy - 0.55, 0.20 if hit else 0.12, BLUE if hit else GREY)
        text(slide, x + 3.05, y + h - 0.72, 1.0, 0.22, "hit", size=9, color=BLUEINK, font=MONO)
    else:  # atten
        gy = y + h - 1.15
        _ground(slide, x + 0.4, gy, w - 0.8)
        _dot(slide, x + w - 0.95, y + 0.65, 0.24, RGBColor(0x28, 0x2D, 0x2D))
        text(slide, x + w - 1.9, y + 0.42, 1.0, 0.22, "LiDAR", size=9, color=MUTED, font=MONO)
        for i, (cx, op) in enumerate(((x + 3.2, 0.85), (x + 4.3, 0.6), (x + 5.4, 0.35))):
            _arrow(slide, x + w - 0.95, y + 0.78, cx, gy - 0.35, BLUE, width=1.2)
            _dot(slide, cx, gy - 0.35, 0.22, BLUE)
        text(slide, x + 3.15, y + 1.10, 2.4, 0.22, "I ← I · e^(−2μL)", size=9, color=BLUEINK,
             font=MONO)


# ---------------------------------------------------------------- slides
def s01_cover():
    s = new_slide()
    header(s, "Báo cáo thực hiện · 2026")
    kicker(s, 2.05, "3D object detection · LiDAR augmentation")
    text(s, ML, 2.20, 7.45, 1.85, "Road Spray Augmentation\ncho BEVFusion", size=36,
         bold=True, color=INK, spacing=1.06)
    text(s, ML, 4.02, 7.4, 0.8,
         "Mô phỏng road spray theo method của paper, áp vào pipeline nuScenes, rồi đo tác dụng "
         "bằng detector LiDAR-only.", size=15, color=MUTED, spacing=1.5)
    chips = ["Paper arXiv 2212.08558", "BEVFusion", "LiDAR-only", "nuScenes → SSPP"]
    x = ML
    for c in chips:
        w = 0.16 * len(c) + 0.42
        card(s, x, 5.45, w, 0.40, fill=WHITE, radius=0.20)
        text(s, x + 0.21, 5.55, w - 0.3, 0.24, c, size=10, color=INK)
        x += w + 0.14
    idx = [("01", "Bài toán và hướng lựa chọn"), ("02", "Method của paper, từng bước"),
           ("03", "Train trên nuScenes, đo trên SSPP")]
    for i, (n, t) in enumerate(idx):
        yy = 2.35 + i * 0.78
        card(s, 9.05, yy, 3.5, 0.62, fill=WHITE, line=None)
        text(s, 9.20, yy + 0.19, 0.5, 0.24, n, size=10, color=BLUEINK, font=MONO)
        text(s, 9.72, yy + 0.16, 2.7, 0.34, t, size=11.5, color=MUTED)
    footer(s, "Road Spray Augmentation · BEVFusion")


def s02_problem():
    s = new_slide()
    header(s, "Phần 1 · Bài toán")
    kicker(s, 0.95, "3D object detection")
    title(s, 1.20, "Bài toán 3DOD")
    lead(s, 1.85, "Road spray tạo cụm điểm giả trên LiDAR và làm detector mất tự tin. "
                  "Hướng chọn: mô phỏng spray để augment dữ liệu train.", w=8.6)
    caps = [("problem-paper.png", "Paper: mô hình road spray cho LiDAR, không cần mô phỏng "
                                  "động lực học chất lỏng."),
            ("problem-table.png", "Kết quả tham khảo trên STF: spray augmentation cải thiện "
                                  "AP ở vùng 0–50 m."),
            ("problem-dataset.png", "Dataset spray thật: 207 scene, 9 mức tốc độ 50–130 km/h.")]
    cw, gap = 3.72, 0.29
    for i, (img, cap) in enumerate(caps):
        x = ML + i * (cw + gap)
        card(s, x, 2.95, cw, 3.05, fill=WHITE)
        s.shapes.add_picture(str(HERE / img), Inches(x + 0.12), Inches(3.07),
                             Inches(cw - 0.24), Inches(2.30))
        text(s, x + 0.16, 5.42, cw - 0.32, 0.55, cap, size=9, color=MUTED, spacing=1.35)
    card(s, ML, 6.18, CW, 0.56, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 6.32, CW - 0.4, 0.3,
         "Câu hỏi: BEVFusion LiDAR-only có học được đặc trưng road spray không?",
         size=12.5, bold=True, color=INK)
    footer(s, "Phần 1 · Bài toán và hướng lựa chọn")


def s03_method():
    s = new_slide()
    header(s, "Phần 2 · Method")
    kicker(s, 0.95, "Paper · Fig. 2")
    title(s, 1.20, "Sáu khối của paper")
    lead(s, 1.85, "Đúng logic Fig. 2. Repo giữ nguyên cơ chế, khác ở nguồn tham số và hệ toạ "
                  "độ — slide đối chiếu ở cuối phần.", w=8.4)
    card(s, ML, 2.55, 5.35, 3.95, fill=WHITE)
    s.shapes.add_picture(str(HERE / "method-flow.png"), Inches(ML + 0.15), Inches(2.70),
                         Inches(5.05), Inches(3.65))
    rows = [("01", "Wet pavement", "Mặt đường ướt — điều kiện để có spray"),
            ("02", "Cluster generation", "Sinh cụm sau đuôi xe theo số đo"),
            ("03", "Append global vector", "Lưu cụm sống qua nhiều frame"),
            ("04", "Update cluster params", "Trôi, giãn, tan theo thời gian"),
            ("05", "Generate spray detections", "Tia LiDAR cắt quả cầu"),
            ("06", "Apply attenuation", "Suy hao và giữ echo mạnh nhất")]
    x0 = ML + 5.75
    for i, (n, name, desc) in enumerate(rows):
        yy = 2.55 + i * 0.66
        if i:
            ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x0), Inches(yy - 0.04),
                                    Inches(CW - 5.75), Inches(0.0075))
            ln.fill.solid()
            ln.fill.fore_color.rgb = LINE
            ln.line.fill.background()
            ln.shadow.inherit = False
        text(s, x0, yy + 0.10, 0.42, 0.24, n, size=9.5, color=BLUEINK, font=MONO)
        text(s, x0 + 0.46, yy + 0.06, CW - 6.2, 0.26, name, size=12.5, bold=True, color=INK)
        text(s, x0 + 0.46, yy + 0.31, CW - 6.2, 0.24, desc, size=9.5, color=MUTED)
    footer(s, "Phần 2 · Method của paper")


def s_steps(n, code, name, head, lead_txt, facts, formula_txt, src, kind, sketch_label):
    s = new_slide()
    header(s, f"Phần 2 · Method · Bước {n}")
    kicker(s, 0.95, code)
    title(s, 1.18, head, size=36)
    _, lead_h = est_lines(lead_txt, 5.0, 13.5, 1.45)
    lead(s, 1.80, lead_txt, w=5.0)
    by = bullets(s, ML, 1.80 + lead_h + 0.14, 5.0, facts, size=10.5)
    fy = by + 0.12
    formula(s, ML, fy, 5.0, formula_txt, size=9)
    codechip(s, fy + 0.30 + 0.235 * len(formula_txt.split("\n")) + 0.14, src)
    sketch(s, kind, 6.35, 2.35, 6.18, 4.40, sketch_label, f"{n:02d}")
    footer(s, f"Phần 2 · Method · Bước {n}")



def s_step2():
    """Buoc 2 — bang cal ADR-0009 + giai thich vi sao co rate."""
    s = new_slide()
    header(s, "Phần 2 · Method · Bước 2")
    kicker(s, 0.92, "02 · Cluster generation")
    title(s, 1.14, "Sinh cụm", size=36)
    lead(s, 1.74, "Số cụm nhìn thấy trong một frame (hộp 20 m): 70–110 đo RoadSpray "
                  "static ở 26–30 m, itr=1; 50/60 paper Fig. 4; 120/130 mô hình. "
                  "Bán kính lognormal, cap p99 1,937 m.", w=5.0, size=9.5)

    # bang do dich
    card(s, 6.35, 2.30, 6.18, 1.12, fill=WHITE)
    text(s, 6.52, 2.40, 5.9, 0.2, "BẢNG CAL · crafter · cụm/frame [ĐO]", size=7.5,
         bold=True, color=MUTED, font=MONO)
    speeds = ["50", "60", "70", "80", "90", "100", "110", "120", "130"]
    vals = ["0,0", "12,9", "38,1", "42,9", "45,3", "46,6", "47,3", "47,6", "47,8"]
    colw = 5.86 / 9
    for i, (sp, v) in enumerate(zip(speeds, vals)):
        cx = 6.52 + i * colw
        text(s, cx, 2.62, colw, 0.18, sp, size=7, color=MUTED, font=MONO,
             align=PP_ALIGN.CENTER)
        hot = sp in ("50", "100", "130")
        text(s, cx, 2.86, colw, 0.24, v, size=9.5 if hot else 8.5,
             bold=hot, color=BLUEINK if hot else INK, font=MONO, align=PP_ALIGN.CENTER)
    text(s, 6.52, 3.10, 5.86, 0.2, "50/60 paper Fig. 4 · 70–110 đo 26–30 m · "
                                   "120/130 mô hình · bất định ±30–40%",
         size=6.5, color=MUTED)

    sketch(s, "spawn", 6.35, 3.52, 6.18, 3.20, "spawn slab · L = |v|·Δt · ego", "02")

    # vi sao co rate
    y = 2.42
    card(s, ML, y, 5.0, 1.62, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.20, y + 0.12, 4.62, 1.40,
         [("Vì sao có rate: ", {"bold": True, "color": INK}),
          ("bảng đo là tồn kho trong hộp 20 m (trạng thái dừng), generator sinh theo "
           "nhịp 0,1 s. Cụm sống T s, mỗi chu kỳ tan 1 − e^(−Δt/T); hộp giữ được "
           "n = ⌊20/d_step⌋ scan ⇒ tồn kho = rate × K_box. Ví dụ @100 km/h, "
           "wfh 1 mm: T = 1,2 s, K_box ≈ 6,09 ⇒ rate ≈ 7,7 cụm/chu kỳ.", {})],
         size=8.5, color=MUTED, spacing=1.4)

    facts = ["rate neo tại wfh tham chiếu 1 mm — wfh chỉ đổi T",
             "rate giữ phân số, cộng dồn phần lẻ (_spawn_credit) — lệch 30–44% nếu làm tròn",
             "Slab dài |v|·Δt (1,4 m @50 · 2,8 @100 · 3,6 @130), rộng 3,4 m, cao 1,5 m"]
    by = bullets(s, ML, 4.18, 5.0, facts, size=9.5)
    formula(s, ML, by + 0.06, 5.0,
            "rate = N_visible(v) / K_box\n"
            "K_box = (1 − p^(n+1))/(1 − p),  p = e^(−Δt/T),  n = ⌊20/d_step⌋\n"
            "r ~ min(0,3012 · e^(0,8·Z), 1,937),  Z ~ N(0,1)", size=7.8)
    codechip(s, by + 0.06 + 0.30 + 0.235 * 3 + 0.10,
             "spray/plume.py:26 · :190 · spray/plume_state.py:225 · ADR-0009", w=5.0)
    footer(s, "Phần 2 · Method · Bước 2")


def add_figure(s, img, x, y, w):
    """Ảnh nếu có; nếu chưa đo lại thì để khung chú thích thay vì crash build."""
    path = HERE / img
    if path.exists():
        s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
        return
    text(s, x, y + 1.6, w, 0.8,
         [("Hình đang đo lại", {"bold": True}),
          ("\nBản re-DBSCAN đã bỏ — chờ metric đúng.", {})],
         size=12, color=MUTED, align=PP_ALIGN.CENTER)


def s10_charts():
    s = new_slide()
    header(s, "Phần 2 · Đối chiếu")
    kicker(s, 0.95, "Generator vs spray thật · nghiệm thu 04/12 · cửa sổ 26–30 m")
    title(s, 1.18, "Đối chiếu: số cụm theo tốc độ", size=34)
    lead(s, 1.76, "Crafter · itr=1 · wfh ghim 1,0 mm · 16 seed · cùng hộp 20 m × 3,4 m × "
                  "(0,15; 1,5] m. 70–130 so trực tiếp; 50/60 theo paper Fig. 4.",
         w=11.2, size=10.5)

    card(s, ML, 2.02, 6.25, 4.10, fill=WHITE)
    add_figure(s, "chart-26-30.png", ML + 0.14, 2.12, 5.97)
    text(s, ML + 0.14, 5.68, 5.97, 0.42,
         [("Đường liền", {"bold": True, "color": BLUEINK}),
          (" = đích bảng cal (thật, itr=1) · ", {}),
          ("nét đứt", {"bold": True, "color": BLUEINK}),
          (" = generator 16 seed + CI. 120–130 là mốc mô hình bão hoà.", {})],
         size=8, color=MUTED, spacing=1.35)

    x, w = ML + 6.45, 5.30
    rows = [("70–90", "0,85 · 0,87 · 0,92×", "thiếu 8–15%"),
            ("100–110", "0,95 · 1,01×", "đạt, trong CI"),
            ("120–130", "1,05 · 1,01×", "mô hình, tự nhất quán"),
            ("50 / 60", "0 / 12,9", "paper Fig. 4")]
    for i, (lab, val, sub) in enumerate(rows):
        y = 2.05 + i * 1.02
        card(s, x, y, w, 0.90, fill=WHITE, accent=BLUE)
        text(s, x + 0.18, y + 0.09, w - 0.32, 0.74,
             [(lab, {"size": 8, "color": BLUEINK, "font": MONO}),
              (val, {"size": 12.5, "bold": True, "color": INK, "font": MONO}),
              (sub, {"size": 8.5, "color": MUTED})],
             spacing=1.15)

    card(s, ML, 6.22, CW, 0.55, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 6.32, CW - 0.44, 0.36,
         [("Sinh bám đích 0,85–1,05×. ", {"bold": True}),
          ("Ba mốc 70–90 thiếu 8–15% — đúng hệ số thể tích (f_z 0,90–0,97 + K_box "
           "slab cuối thừa 5–7%), không phải lỗi bảng.", {})],
         size=10.5, color=INK)
    footer(s, "Phần 2 · Đối chiếu (1/2)")


def s10b_shape():
    s = new_slide()
    header(s, "Phần 2 · Đối chiếu")
    kicker(s, 0.95, "Generator vs spray thật · Fig. 11b · cửa sổ 45–55 m · hộp 50 m")
    title(s, 1.18, "Đối chiếu 50 m — giới hạn ngoại suy", size=34)
    lead(s, 1.76, "Crafter · itr=1 · ego đỗ · hộp 50 m sau đuôi (phủ hết vệt) · DBSCAN "
                  "góc 0,7°/minPts 3 · 3 bag/tốc độ. Paper Fig. 11b đo object 50 m, "
                  "vùng spray không ghi kích thước.", w=11.4, size=10.5)

    card(s, ML, 2.10, CW, 4.18, fill=WHITE)
    add_figure(s, "chart-50m-box50.png", ML + 0.95, 2.20, 9.80)
    text(s, ML + 0.95, 6.02, 9.80, 0.30,
         [("Trái: cụm/frame", {"bold": True, "color": BLUEINK}),
          (" — thật 1,0→16,0; sinh ~1,0 (DBSCAN toàn vùng gộp plume).  ", {}),
          ("Phải: det/frame", {"bold": True, "color": BLUEINK}),
          (" — thật 45→418; sinh 0→142. Paper: 20 / 43 / 70 cụm @80/100/130.", {})],
         size=8, color=MUTED, spacing=1.35)

    card(s, ML, 6.38, CW, 0.48, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 6.46, CW - 0.44, 0.32,
         [("Hộp 50 m sửa được vệt thật, nhưng generator không ngoại suy được. ", {"bold": True}),
          ("@100 km/h: thật 11,2 cụm / 276 det; sinh 1,1 / 84; paper 43 / 1.000. "
           "50 m chỉ để chẩn đoán, không phải target calibration.", {})],
         size=9.5, color=INK)
    footer(s, "Phần 2 · Đối chiếu (2/2)")


def s10c_fig10():
    s = new_slide()
    header(s, "Phần 2 · Visualize")
    kicker(s, 0.95, "Visualize · Paper Fig. 10 · static")
    title(s, 1.18, "Một scan: thật vs mô phỏng", size=34)
    lead(s, 1.80, "VW Crafter · 100 km/h · ego đỗ · xe ở ~40,6 m · wfh 1,0 mm. Trái: "
                  "scan thật từ Crafter_static. Phải: cùng nền + plume generator sau "
                  "raycast.", w=11.4, size=10.5)

    card(s, ML, 2.05, 6.15, 4.72, fill=WHITE)
    add_figure(s, "fig10-static-100kmh-40m.png", ML + 0.42, 2.14, 5.30)
    text(s, ML + 0.10, 6.38, 5.95, 0.30,
         [("Cam", {"bold": True, "color": BLUEINK}),
          (" = điểm thật / mô phỏng trong vùng spray; xanh = nền tĩnh; "
           "hộp nét đứt = box Crafter.", {})],
         size=8, color=MUTED, spacing=1.35)

    x, w = ML + 6.55, 5.15
    bullets(s, x, 2.15, w, [
        "Thật: scan 100 km/h, itr=1, car centre 40,6 m; ego đứng yên.",
        "Mô phỏng: cùng nền, generator warm-start 20 frame (từ ~12 m), raycast 54.750 tia → 216 det.",
        "Khác biệt: vệt thật dày và liền; plume sinh thưa hơn, bám sát đuôi xe.",
        "Nguồn: Crafter_static · fig10-static-100kmh-40m.png",
    ], size=10.5)
    card(s, x, 5.95, w, 0.95, fill=PALE, line=None, accent=BLUE)
    text(s, x + 0.18, 6.05, w - 0.32, 0.78,
         [("Đọc cùng slide trước: ", {"bold": True}),
          ("số cụm/frame đo trong hộp 50 m nên chỉ là một phần của vệt; "
           "hình này cho thấy mật độ và độ dài.", {})],
         size=9, color=INK, spacing=1.35)
    footer(s, "Phần 2 · Visualize · Fig. 10")


def s11_videos():
    s = new_slide()
    header(s, "Phần 2 · Visualize")
    kicker(s, 0.95, "Visualize")
    title(s, 1.18, "Generator trong chuyển động", size=36)
    lead(s, 1.80, "Ba clip 30 m render từ chính code spray/ — cửa sổ cal mới: 60 km/h thưa "
                  "theo paper Fig. 4; 120 km/h bão hoà; 130 km/h wfh 0,75 cho trail ngắn "
                  "(T = 1,4 s).", w=11.2, size=11.5)
    vids = [("gen_60kmh_30m.mp4", "poster_60kmh_30m.jpg", "Generator · 60 km/h @30 m",
             "rate 3,0 theo Fig. 4 · 29,4 det/frame, 15,1 cụm sống"),
            ("gen_120kmh_30m.mp4", "poster_120kmh_30m.jpg", "Generator · 120 km/h @30 m",
             "bão hoà · 1.039,8 det/frame, 128,8 cụm sống"),
            ("gen_130kmh_wfh075_30m.mp4", "poster_130kmh_wfh075_30m.jpg",
             "Generator · 130 km/h @30 m",
             "wfh 0,75 mm · 993,6 det/frame, 106,1 cụm sống")]
    cw, gap = 3.72, 0.29
    for i, (mp4, poster, lab, cap) in enumerate(vids):
        x = ML + i * (cw + gap)
        card(s, x, 2.85, cw, 3.25, fill=WHITE)
        try:
            s.shapes.add_movie(str(HERE / mp4), Inches(x + 0.14), Inches(2.97),
                               Inches(cw - 0.28), Inches(2.30),
                               poster_frame_image=str(HERE / poster), mime_type="video/mp4")
        except Exception:
            s.shapes.add_picture(str(HERE / poster), Inches(x + 0.14), Inches(2.97),
                                 Inches(cw - 0.28), Inches(2.30))
        text(s, x + 0.18, 5.38, cw - 0.36, 0.62,
             [(f"{lab} — ", {"bold": True, "color": INK}), (cap, {})],
             size=9, color=MUTED, spacing=1.35)
    card(s, ML, 6.28, CW, 0.52, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 6.40, CW - 0.44, 0.3,
         [("Đọc kèm slide trước: ", {"bold": True}),
          ("clip 30 m khớp cửa sổ cal 26–30 m; 60 km/h cố ý thưa theo paper, "
           "120–130 cho thấy trạng thái bão hoà của plume.", {})],
         size=10.5, color=INK)
    footer(s, "Phần 2 · Generator trong chuyển động")


def s12_pipeline():
    s = new_slide()
    header(s, "Phần 3 · Training")
    kicker(s, 0.95, "Training pipeline")
    title(s, 1.18, "Train trên nuScenes · đo trên SSPP", size=36)
    lead(s, 1.85, "Fine-tune BEVFusion LiDAR-only với plume augmentation trên nuScenes; thước "
                  "đo là eval zero-shot trên SSPP, paired A/B theo scene.", w=9.8)
    stops = [("Dữ liệu vào", "train nuScenes\neval SSPP"), ("Chuẩn hoá", "scene, box, tốc độ"),
             ("Chọn lead", "0 hoặc 1 xe/frame"), ("Cache", "sinh tuần tự, offline"),
             ("A/B", "khác đúng 1 bước"), ("Kernel", "boot gate và train"),
             ("Chấm", "zero-shot SSPP\npaired theo scene")]
    n = len(stops)
    span = CW - 0.4
    step = span / (n - 1)
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(ML + 0.2), Inches(3.35),
                              Inches(span), Inches(0.018))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()
    line.shadow.inherit = False
    for i, (name, desc) in enumerate(stops):
        cx = ML + 0.2 + i * step
        _dot(s, cx, 3.08, 0.20, PAPER)
        ring = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.10), Inches(2.98),
                                  Inches(0.20), Inches(0.20))
        ring.fill.background()
        ring.line.color.rgb = BLUE
        ring.line.width = Pt(2.4)
        ring.shadow.inherit = False
        text(s, cx - 0.90, 3.86, 1.80, 0.26, name, size=12, bold=True, color=INK,
             align=PP_ALIGN.CENTER)
        text(s, cx - 0.90, 4.16, 1.80, 0.55, desc.replace("\n", " "), size=9,
             color=MUTED, align=PP_ALIGN.CENTER, spacing=1.3)
    card(s, ML, 5.45, CW, 0.72, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 5.58, CW - 0.44, 0.45,
         [("Nguồn: ", {"bold": True}),
          ("docs/train-pipeline-graph.html · 25 node, 26 edge. Mini run đã chạy hết luồng; "
           "phần còn thiếu là tài nguyên cho full nuScenes.", {})], size=10.5, color=MUTED)
    footer(s, "Phần 3 · Training pipeline")


def s13_normalize():
    s = new_slide()
    header(s, "Phần 3 · Chuẩn hoá")
    kicker(s, 0.95, "nuScenes → plume context")
    title(s, 1.18, "Năm bước chuẩn hoá", size=36)
    lead(s, 1.82, "Mỗi frame phải thành một context đúng quy ước của generator.", w=8.0)
    steps = [("01", "Scene", "Vá scene_token từ scene_map; thiếu thì raise, không rơi về "
                            "token frame."),
             ("02", "Box", "z tâm → z đáy; đổi w↔l; lọc car và truck."),
             ("03", "Tốc độ", "Bốc 1 trong 9 mốc đo theo scene, không dùng ego speed thật."),
             ("04", "Lead", "x > 0, x ≤ 50, |y| ≤ 5; gần nhất thắng ⇒ 0 hoặc 1 nguồn "
                            "phun/frame."),
             ("05", "Context", "ego/object speed, wfh, road_z, box, velocity.")]
    cw, gap = 2.20, 0.19
    for i, (n, name, desc) in enumerate(steps):
        x = ML + i * (cw + gap)
        card(s, x, 2.50, cw, 1.62, fill=WHITE)
        text(s, x + 0.16, 2.62, 0.5, 0.22, n, size=9.5, color=BLUEINK, font=MONO)
        text(s, x + 0.16, 2.86, cw - 0.32, 0.26, name, size=12, bold=True, color=INK)
        text(s, x + 0.16, 3.16, cw - 0.32, 0.90, desc, size=8.5, color=MUTED, spacing=1.35)
        if i < len(steps) - 1:
            text(s, x + cw + 0.01, 3.12, 0.18, 0.24, "→", size=12, color=GREY)

    # conversion cards
    card(s, ML, 4.30, 3.55, 0.72, fill=WHITE)
    text(s, ML + 0.16, 4.40, 3.25, 0.2, "nuScenes", size=8.5, bold=True, color=MUTED)
    text(s, ML + 0.16, 4.60, 3.25, 0.22, "[x, y, z_tâm, w, l, h, yaw]", size=9, font=MONO,
         color=INK)
    text(s, ML + 3.70, 4.45, 0.9, 0.44, "z−h/2\nw↔l", size=9, font=MONO, color=BLUEINK,
         align=PP_ALIGN.CENTER)
    card(s, ML + 4.70, 4.30, 4.30, 0.72, fill=WHITE)
    text(s, ML + 4.86, 4.40, 4.0, 0.2, "Generator", size=8.5, bold=True, color=MUTED)
    text(s, ML + 4.86, 4.60, 4.0, 0.22, "[x, y, z_đáy, L, W, H, yaw, vx, vy]", size=9,
         font=MONO, color=INK)
    card(s, ML + 9.30, 4.30, 2.45, 0.72, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 9.46, 4.42, 2.2, 0.5,
         "Ảnh: lead ✓ x=50 m · |y|≤5 m", size=8.5, color=MUTED, spacing=1.3)

    card(s, ML, 5.18, CW, 0.98, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 5.29, CW - 0.44, 0.80,
         [("Vì sao bốc tốc độ: ", {"bold": True}),
          ("nuScenes đô thị có p50 18,4 km/h, dưới ngưỡng 50 km/h của bảng cụm (generator "
           "trả 0 cụm). Vận tốc không nằm trong đầu vào của detector, nên plume dùng một "
           "tốc độ trong miền hiệu chuẩn 50–130 km/h — phải khai rõ đây không phải tốc độ "
           "của frame.", {})], size=10, color=MUTED, spacing=1.4)
    codechip(s, 6.30, "spray/nuscenes_context.py:60 · :137 · :207 · :264")
    footer(s, "Phần 3 · Chuẩn hoá dữ liệu")


def s14_cache():
    s = new_slide()
    header(s, "Phần 3 · Cache")
    kicker(s, 0.95, "Offline · một lần")
    title(s, 1.18, "Sinh plume trước khi train", size=36)

    card(s, ML, 2.10, 6.55, 4.55, fill=WHITE)
    text(s, ML + 0.35, 2.35, 5.9, 0.22, "keyframe nuScenes · 0,5 s", size=9, color=MUTED,
         font=MONO)
    gy = 2.95
    _ground(s, ML + 0.35, gy, 5.85)
    for i in range(5):
        cx = ML + 0.75 + i * 1.30
        _dot(s, cx, gy - 0.02, 0.18)
        text(s, cx - 0.25, gy + 0.14, 0.6, 0.2, ["0,0", "0,1", "0,2", "0,3", "0,4"][i],
             size=8.5, color=MUTED, font=MONO)
    text(s, ML + 5.85, gy + 0.14, 0.6, 0.2, "0,5 s", size=8.5, color=MUTED, font=MONO)
    text(s, ML + 0.35, 3.42, 5.9, 0.24, "dt = 0,1 s · substeps = 5", size=10.5,
         color=BLUEINK, font=MONO)
    card(s, ML + 0.35, 3.75, 5.85, 0.86, fill=PALE, line=None)
    text(s, ML + 0.55, 3.88, 5.5, 0.24, "PlumeState · một state xuyên scene", size=10.5,
         color=BLUEINK, font=MONO)
    text(s, ML + 0.55, 4.18, 5.5, 0.24, "advance → prune → spawn, lặp 5 lần", size=9.5,
         color=MUTED, font=MONO)
    _arrow(s, ML + 3.30, 4.70, ML + 3.30, 5.02, GREY, width=1.5)
    card(s, ML + 0.35, 5.10, 5.85, 0.86, fill=WHITE)
    text(s, ML + 0.55, 5.22, 5.5, 0.24, "cache.npz · tokens · offsets · points", size=10.5,
         font=MONO, color=INK)
    text(s, ML + 0.55, 5.52, 5.5, 0.24, "tra token → (M, 5) · frame không lead vẫn có "
                                         "entry rỗng", size=9, color=MUTED, font=MONO)

    facts = [("1", "Tuần tự theo (scene, timestamp)",
              "Generator có trạng thái; chạy song song sẽ làm mật độ sụp mà không báo lỗi."),
             ("2", "Chu kỳ 0,1 s · substeps = 5",
              "Keyframe cách 0,5 s; dt = 0,5 một bước làm cụm thưa còn 0,23–0,51× "
              "(prune dùng e^(−Δt/T)). Lặp 5 bước 0,1 s khôi phục đích ±10%."),
             ("3", "Deterministic",
              "Cùng token → cùng đám mây ở mọi epoch; dataloader nhiều worker an toàn."),
             ("4", "Entry rỗng vẫn ghi",
              "Dataloader tra token nào cũng thấy, kể cả frame không có xe dẫn.")]
    x = ML + 6.85
    fw = CW - 6.85
    for i, (n, name, desc) in enumerate(facts):
        yy = 2.10 + i * 1.13
        card(s, x, yy, fw, 1.02, fill=WHITE)
        _dot(s, x + 0.27, yy + 0.28, 0.30, PALE)
        text(s, x + 0.18, yy + 0.18, 0.22, 0.2, n, size=8.5, color=BLUEINK, font=MONO)
        text(s, x + 0.50, yy + 0.14, fw - 0.65, 0.24, name, size=11, bold=True, color=INK)
        text(s, x + 0.50, yy + 0.42, fw - 0.65, 0.55, desc, size=8.5, color=MUTED,
             spacing=1.3)
    codechip(s, 6.78, "scripts/build_plume_cache.py:230 · spray/plume_cache_transform.py:28")
    footer(s, "Phần 3 · Sinh cache offline")


def s15_ab():
    s = new_slide()
    header(s, "Phần 3 · A/B")
    kicker(s, 0.95, "Hai arm · một biến")
    title(s, 1.18, "Khác đúng một bước", size=36)
    lead(s, 1.82, "Cùng ngân sách, cùng pipeline; arm B chèn đúng một transform. Pipeline "
                  "dùng leaf mini_lidar — đã bỏ 7 bước camera/map và tắt use_camera "
                  "(checkpoint lidar-only có 0 key encoders.camera).", w=7.6, size=11)

    def lane(y, tag, names, bump=None, count="17 bước"):
        text(s, ML, y + 0.10, 0.75, 0.22, tag, size=8.5, bold=True, color=MUTED, font=MONO)
        x = ML + 0.82
        for nm in names:
            w = 0.62 if nm != "..." else 0.40
            on = (nm == bump)
            card(s, x, y, w, 0.38, fill=PALE if on else WHITE,
                 line=BLUE if on else LINE, radius=0.08)
            text(s, x, y + 0.11, w, 0.18, nm, size=7.5,
                 color=BLUEINK if on else MUTED, align=PP_ALIGN.CENTER)
            x += w + 0.075
        card(s, x, y, 0.78, 0.38, fill=WHITE, radius=0.08)
        text(s, x, y + 0.11, 0.78, 0.18, count, size=7.5, color=MUTED, align=PP_ALIGN.CENTER)

    seq_a = ["Load", "Anno", "...", "Rot", "Flip", "Range", "Format", "..."]
    seq_b = ["Load", "Anno", "Plume", "...", "Rot", "Flip", "Range", "Format", "..."]
    lane(2.60, "ARM A", seq_a)
    lane(3.12, "ARM B", seq_b, bump="Plume", count="18 bước")

    card(s, ML, 3.80, CW, 1.28, fill=WHITE)
    text(s, ML + 0.22, 3.92, 3.0, 0.22, "TRAIN_SPEC", size=8.5, bold=True, color=MUTED,
         font=MONO)
    spec = [("seed", "0"), ("max_iters", "2.000"), ("optimizer", "AdamW 1e−4"),
            ("batch", "4"), ("grad_clip", "35"), ("warmup", "0"),
            ("eval_every", "500"), ("weight_decay", "0,01")]
    for i, (k, v) in enumerate(spec):
        col, row = i % 4, i // 4
        xx = ML + 0.22 + col * 2.95
        yy = 4.18 + row * 0.40
        text(s, xx, yy, 1.5, 0.22, k, size=9, color=MUTED, font=MONO)
        text(s, xx + 1.30, yy, 1.6, 0.22, v, size=9, bold=True, color=INK)

    card(s, ML, 5.22, CW, 0.48, fill=WHITE)
    text(s, ML + 0.20, 5.35, 1.85, 0.22, "LoadAnnotations3D", size=9, font=MONO, color=INK)
    text(s, ML + 2.12, 5.35, 0.3, 0.22, "→", size=10, color=GREY)
    card(s, ML + 2.42, 5.27, 2.10, 0.38, fill=PALE, line=BLUE, radius=0.08)
    text(s, ML + 2.42, 5.37, 2.10, 0.22, "PlumeCacheTransform", size=9, font=MONO,
         color=BLUEINK, align=PP_ALIGN.CENTER)
    text(s, ML + 4.62, 5.35, 0.3, 0.22, "→", size=10, color=GREY)
    text(s, ML + 4.92, 5.35, 2.1, 0.22, "GlobalRotScaleTrans", size=9, font=MONO, color=INK)
    text(s, ML + 7.20, 5.34, 4.3, 0.3, "GT đã nạp; augmentation hình học phải biến đổi cả "
                                       "plume cùng points.", size=8.5, color=MUTED,
         align=PP_ALIGN.RIGHT)

    card(s, ML, 5.84, CW, 0.60, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 5.96, CW - 0.44, 0.4,
         [("Bất biến: ", {"bold": True}),
          ("diff_paths(A, B) phải trả đúng 1 đường. So theo chuỗi type, không theo index — "
           "chèn 1 bước làm lệch toàn bộ index phía sau.", {})], size=10, color=MUTED)
    codechip(s, 6.60, "spray/ab_config.py:16 · :65 · :82")
    footer(s, "Phần 3 · Cấu hình A/B")


def s16_boot():
    s = new_slide()
    header(s, "Phần 3 · Kernel boot")
    kicker(s, 0.95, "Fail sớm")
    title(s, 1.18, "Boot gate trước khi đốt GPU", size=36)
    lead(s, 1.82, "Tầng boot chạy bằng Python hệ thống, trước 25 phút build venv.", w=8.0)
    gates = [("01", "Code và pin", "Extract code dataset; clone BEVFusion đúng pin da93b27; "
                                   "assert commit thật sự là pin đó.", "sai pin → fail"),
             ("02", "Checkpoint", "LiDAR-only phải đúng 33.362.653 byte; bản fusion "
                                  "163.715.701 byte bị từ chối.", "sai byte → fail"),
             ("03", "Dữ liệu", "Đủ ann_file, data_root, dbinfos, maps, plume_cache trước "
                               "khi build.", "thiếu → fail"),
             ("04", "Cache", "Đếm token rỗng; mọi frame phải có entry, kể cả frame không "
                             "có xe dẫn.", "empty > 0 → exit 3"),
             ("05", "Venv", "Python 3.8 · torch 1.10.1+cu113 · mmcv-full 1.4.0, cài đúng "
                            "pin.", "lệch pin → fail"),
             ("06", "Build", "Compile CUDA ops; re-exec ở tầng train sau khi venv xong.",
              "ops lỗi → fail")]
    cw, gap = 1.86, 0.13
    for i, (n, name, desc, fail) in enumerate(gates):
        x = ML + i * (cw + gap)
        card(s, x, 2.55, cw, 2.85, fill=WHITE)
        text(s, x + 0.16, 2.70, 0.5, 0.22, n, size=9, color=BLUEINK, font=MONO)
        text(s, x + 0.16, 2.98, cw - 0.32, 0.28, name, size=11, bold=True, color=INK)
        text(s, x + 0.16, 3.30, cw - 0.32, 1.30, desc, size=8, color=MUTED, spacing=1.35)
        card(s, x + 0.16, 4.78, cw - 0.32, 0.44, fill=PALE, line=None)
        text(s, x + 0.24, 4.90, cw - 0.48, 0.24, fail, size=7.5, color=BLUEINK)
        if i < len(gates) - 1:
            text(s, x + cw - 0.01, 3.75, 0.16, 0.24, "→", size=11, color=GREY)
    card(s, ML, 5.62, CW, 0.72, fill=PALE, line=None, accent=BLUE)
    text(s, ML + 0.22, 5.72, CW - 0.44, 0.55,
         [("Cái bẫy: ", {"bold": True}),
          ("checkpoint fusion 163.715.701 byte vẫn “load thành công” với strict=False, "
           "nhưng model chỉ được khởi tạo một nửa. Vì vậy phải kiểm tra số byte.", {})],
         size=10, color=MUTED, spacing=1.4)
    codechip(s, 6.52, "kaggle/train_nuscenes/main.py:59 · :195 · :368 · :414")
    footer(s, "Phần 3 · Kernel boot gate")


def s17_trainloop():
    s = new_slide()
    header(s, "Phần 3 · Train loop")
    kicker(s, 0.95, "2.000 iteration")
    title(s, 1.18, "Vòng train có kiểm chứng plume", size=36)

    card(s, ML, 2.20, 6.30, 4.35, fill=WHITE)
    boxes = [("batch", ML + 0.75), ("forward", ML + 2.15), ("loss", ML + 3.60),
             ("backward", ML + 4.85)]
    for name, x in boxes:
        card(s, x, 2.65, 1.05, 0.52, fill=PALE if name == "batch" else WHITE, radius=0.09)
        text(s, x, 2.79, 1.05, 0.22, name, size=9.5, font=MONO, color=INK,
             align=PP_ALIGN.CENTER)
        _dot(s, x + 0.52, 2.62, 0.22, PALE)
    for a, b in ((0, 1), (1, 2), (2, 3)):
        _arrow(s, boxes[a][1] + 1.07, 2.91, boxes[b][1] - 0.02, 2.91, GREY, width=1.5)
    _arrow(s, boxes[3][1] + 0.52, 3.19, boxes[3][1] + 0.52, 4.55, GREY, width=1.5)
    _arrow(s, boxes[3][1] + 0.52, 4.55, boxes[0][1] + 0.52, 4.55, GREY, width=1.5)
    _arrow(s, boxes[0][1] + 0.52, 4.55, boxes[0][1] + 0.52, 3.19, GREY, width=1.5)
    text(s, ML + 2.35, 4.38, 2.6, 0.24, "step · lặp 2.000 lần", size=9.5, color=BLUEINK,
         font=MONO)
    for i, lab in enumerate(("batch: token → cache", "forward: plume nối vào points",
                             "loss: phải hữu hạn")):
        text(s, ML + 0.75, 5.05 + i * 0.34, 5.0, 0.24, lab, size=8.5, color=MUTED)

    checks = [("1", "Checkpoint khớp kiến trúc",
               "strict=False nhưng missing và unexpected phải rỗng.", False),
              ("2", "Plume vào được model",
               "Mọi token trong batch phải có cache > 0 điểm; nếu không, dừng với "
               "AB_FAILED plume_empty.", True),
              ("3", "Loss hữu hạn",
               "Loss không hữu hạn → AB_FAILED, không tin log suông.", True),
              ("4", "Log AB_STEP",
               "Ghi n_points_min/max/sum; arm B phải > arm A trên cùng frame.", False)]
    x = ML + 6.70
    cw = CW - 6.70
    for i, (n, name, desc, mono) in enumerate(checks):
        yy = 2.20 + i * 1.10
        card(s, x, yy, cw, 0.98, fill=WHITE)
        _dot(s, x + 0.27, yy + 0.27, 0.30, PALE)
        text(s, x + 0.18, yy + 0.17, 0.22, 0.2, n, size=8.5, color=BLUEINK, font=MONO)
        text(s, x + 0.50, yy + 0.13, cw - 0.65, 0.24, name, size=11, bold=True, color=INK)
        text(s, x + 0.50, yy + 0.41, cw - 0.65, 0.50, desc, size=8.5, color=MUTED,
             spacing=1.3)
    codechip(s, 6.72, "kaggle/train_nuscenes/main.py:479 · :616 · :698 · :723")
    footer(s, "Phần 3 · Vòng train")


def s18_eval():
    s = new_slide()
    header(s, "Phần 3 · Đánh giá")
    kicker(s, 0.92, "SSPP · 3-fold leave-speed-out")
    title(s, 1.12, "Eval zero-shot trên SSPP", size=34)
    lead(s, 1.72, "Model chỉ train trên nuScenes — SSPP thuần eval. Model 0 / A / B chấm "
                  "trên cùng frame, paired theo scene.", w=11.2, size=11)

    nums = [("207", "scene · 17.419 frame"), ("36", "human box · 2.587 frame · itr = 1"),
            ("171", "pseudo box · 14.832 frame · itr 2…6"),
            ("1×", "mỗi scene test đúng 1 lần (pooled)")]
    for i, (big, sub) in enumerate(nums):
        col, row = i % 2, i // 2
        x = ML + col * 2.76
        yy = 2.20 + row * 0.98
        card(s, x, yy, 2.62, 0.86, fill=WHITE)
        text(s, x + 0.18, yy + 0.12, 1.0, 0.42, big, size=24, color=BLUEINK, font=MONO,
             spacing=1.0)
        text(s, x + 0.18, yy + 0.58, 2.30, 0.24, sub, size=8, color=MUTED)

    rows = [("QUYẾT ĐỊNH — human n=36", "MDE 0,90 det/frame · paired theo scene"),
            ("PHỤ — +pseudo n=207", "MDE 0,38 · chỉ tin khi RANK khớp")]
    for i, (h, d) in enumerate(rows):
        x = ML + i * 2.76
        card(s, x, 4.16, 2.62, 0.92, fill=WHITE)
        text(s, x + 0.16, 4.26, 2.34, 0.22, h, size=8, bold=True, color=INK, font=MONO)
        text(s, x + 0.16, 4.52, 2.34, 0.46, d, size=8, color=MUTED, spacing=1.3)

    chips = ["1 box/frame", "nhãn = hàm của cloud", "thưa gấp 2,2×"]
    x = ML
    for c in chips:
        w = 0.085 * len(c) + 0.34
        card(s, x, 5.22, w, 0.34, fill=WHITE, radius=0.17)
        text(s, x + 0.17, 5.30, w - 0.26, 0.2, c, size=8.5, color=INK, font=MONO)
        x += w + 0.12

    # folds
    fx = ML + 5.70
    fw = (CW - 5.70 - 0.30) / 3
    folds = [("FOLD 1", "50 · 80 · 110", "6.707"), ("FOLD 2", "60 · 90 · 120", "5.338"),
             ("FOLD 3", "70 · 100 · 130", "5.374")]
    for i, (tag, sp, fr) in enumerate(folds):
        x = fx + i * (fw + 0.15)
        card(s, x, 2.20, fw, 1.45, fill=WHITE)
        text(s, x + 0.14, 2.30, fw - 0.28, 0.2, tag, size=7.5, bold=True, color=MUTED,
             font=MONO)
        text(s, x + 0.14, 2.54, fw - 0.28, 0.2, "Test", size=8, bold=True, color=MUTED)
        text(s, x + 0.14, 2.72, fw - 0.28, 0.2, sp, size=8, color=INK)
        text(s, x + 0.14, 3.02, fw - 0.28, 0.2, "Frame", size=8, bold=True, color=MUTED)
        text(s, x + 0.14, 3.20, fw - 0.28, 0.2, fr, size=8, color=INK)
    card(s, fx, 3.78, CW - 5.70, 1.30, fill=PALE, line=None, accent=BLUE)
    text(s, fx + 0.18, 3.90, CW - 6.06, 1.05,
         [("Gate pseudo: ", {"bold": True, "color": INK}),
          ("BEV IoU p50 ≥ 0,90 — đo 0,929 / 0,931 · 3D IoU p50 ≥ 0,85 — đo 0,872.\n", {}),
          ("match=0 ⇒ chỉ còn human n=36.", {})], size=8.5, color=MUTED, spacing=1.45)

    rules = [("1 · GHÉP CẶP", "Chỉ giữ frame có đủ dự đoán của mọi checkpoint trên cùng frame."),
             ("2 · TÍNH Δ", "Δ từng scene trước, rồi mới gộp; không gộp frame trước."),
             ("3 · CI95", "Bootstrap percentile 20.000 lần theo scene; báo effect size.")]
    rw = (CW - 0.30) / 3
    for i, (h, d) in enumerate(rules):
        x = ML + i * (rw + 0.15)
        card(s, x, 5.72, rw, 0.72, fill=WHITE)
        text(s, x + 0.15, 5.80, rw - 0.3, 0.2, h, size=7.5, bold=True, color=BLUEINK,
             font=MONO)
        text(s, x + 0.15, 6.02, rw - 0.3, 0.36, d, size=8, color=MUTED, spacing=1.3)
    codechip(s, 6.56, "docs/adr/0006 · D1 · D4 · issues/14-rank-check-pseudo.md · "
                      "scripts/ab_eval.py")
    footer(s, "Phần 3 · Thiết kế đánh giá")


def s19_metrics():
    s = new_slide()
    header(s, "Phần 3 · Metrics")
    kicker(s, 0.95, "Định nghĩa")
    title(s, 1.18, "Đo cái gì, khớp thế nào", size=36)
    lead(s, 1.82, "Khớp label-agnostic với mọi xe; mỗi frame có thể có 1–2 box.", w=8.0)
    mets = [("01 · KHỚP", "Một quy tắc",
             "Dự đoán và GT khớp khi BEV IoU ≥ 0,5, score ≥ τ = 0,20, range ≤ 54 m.",
             "IoU_bev ≥ 0,5\nscore ≥ τ\n‖xy‖ ≤ 54 m"),
            ("02 · ĐẾM", "TP · FP · FN",
             "Mỗi GT khớp tối đa một dự đoán; dự đoán thừa là FP, GT bỏ sót là FN.",
             "recall = TP / (TP + FN)\nprecision = TP / (TP + FP)\nFP/frame = FP / n_frames"),
            ("03 · KẾT LUẬN", "Paired theo scene",
             "Tính Δ cho từng scene, rồi bootstrap percentile 20.000 lần (T23).",
             "Δ_scene = metric(B) − metric(A)\nCI95 = percentile(bootstrap)\n"
             "claim khi cận dưới CI ≥ X")]
    cw, gap = 3.72, 0.29
    for i, (num, name, desc, eq) in enumerate(mets):
        x = ML + i * (cw + gap)
        card(s, x, 2.45, cw, 2.35, fill=WHITE)
        text(s, x + 0.18, 2.57, cw - 0.36, 0.2, num, size=8.5, color=BLUEINK, font=MONO)
        text(s, x + 0.18, 2.82, cw - 0.36, 0.26, name, size=13, bold=True, color=INK)
        text(s, x + 0.18, 3.12, cw - 0.36, 0.55, desc, size=9, color=MUTED, spacing=1.35)
        card(s, x + 0.18, 3.72, cw - 0.36, 0.95, fill=PALE, line=None)
        text(s, x + 0.34, 3.82, cw - 0.60, 0.8, eq, size=8, font=MONO,
             color=RGBColor(0x1B, 0x3A, 0x42), spacing=1.4)

    # confusion matrix
    mx, my = ML, 5.05
    text(s, mx + 0.75, my - 0.02, 1.6, 0.2, "Dự đoán +", size=7.5, color=MUTED,
         align=PP_ALIGN.CENTER)
    text(s, mx + 2.55, my - 0.02, 1.6, 0.2, "Dự đoán −", size=7.5, color=MUTED,
         align=PP_ALIGN.CENTER)
    text(s, mx - 0.05, my + 0.42, 0.7, 0.2, "GT +", size=7.5, color=MUTED)
    text(s, mx - 0.05, my + 1.02, 0.7, 0.2, "GT −", size=7.5, color=MUTED)
    cells = [("TP", "khớp, vào recall", PALE, 0.75, 0.25), ("FN", "xe thật bị bỏ",
                                                             RGBColor(0xFD, 0xF0, 0xEA), 2.55, 0.25),
             ("FP", "spray bị đoán thành xe", RGBColor(0xFB, 0xEE, 0xEC), 0.75, 0.85),
             ("TN", "không dùng trong metric", RGBColor(0xF4, 0xF0, 0xEA), 2.55, 0.85)]
    for name, desc, fill, dx, dy in cells:
        card(s, mx + dx, my + dy, 1.70, 0.50, fill=fill, line=None)
        text(s, mx + dx + 0.14, my + dy + 0.07, 1.5, 0.2, name, size=9, bold=True,
             color=INK, font=MONO)
        text(s, mx + dx + 0.14, my + dy + 0.26, 1.5, 0.2, desc, size=7.5, color=MUTED)

    notes = [("Không pass/fail nhị phân:", " báo effect size + CI95; primary metric là "
                                           "FP/frame và recall."),
             ("Đơn vị bootstrap:", " scene, không phải frame — frame trong cùng scene "
                                   "không độc lập.")]
    ny = 5.08
    for h, d in notes:
        card(s, ML + 4.70, ny, CW - 4.70, 0.52, fill=WHITE, accent=BLUE)
        text(s, ML + 4.90, ny + 0.14, CW - 5.10, 0.3,
             [(h, {"bold": True}), (d, {})], size=8.5, color=MUTED, spacing=1.35)
        ny += 0.62
    codechip(s, 6.44, "proxy_eval/matcher.py:33 · scripts/sspp_infer.py:750 · :860 · "
                      "ADR-0006 D3")
    footer(s, "Phần 3 · Định nghĩa metric")


# ---------------------------------------------------------------- build
s01_cover()
s02_problem()
s03_method()
s_steps(1, "01 · Wet pavement", None, "Mặt đường ướt",
        "Paper làm mất điểm ground do phản xạ gương. Repo không dùng bước này — mặt đường "
        "ướt đi vào generator qua wfh (water film height).",
        ["Paper: wet ground model của paper tuyết [9] — ground returns biến mất",
         "Repo: apply_wet_ground chỉ tính wet_stats; point cloud không đổi",
         "wfh bốc ngẫu nhiên theo scene: 0,1 + Exp(mean 1,0) mm, clip [0,1; 1,2] mm",
         "wfh chỉ tác động qua tuổi thọ cụm T — không đổi mật độ spawn"],
        "wfh = 0,1 + Exp(mean = 1,0) mm,  clip [0,1; 1,2]\n"
        "T = 0,02 · wfh_mm · (v_kmh − 50) + 0,2  [s]\n"
        "points_out = points_clean",
        "spray/plume_context.py:224 · spray/plume.py:371 · spray/wet_ground.py:140",
        "wet", "sensor · ground returns bị mất · wfh → T")
s_step2()
s_steps(3, "03 · Append global vector", None, "Kho cụm",
        "Cụm sống qua nhiều frame trong một kho, khóa theo scene và object.",
        ["Khóa: (scene_token, object_id)", "Reset khi scene_token đổi",
         "Warm start chạy trước frame đầu",
         "Tuổi bắt đầu −Δt nên cụm không nổ ngay"],
        "state[(scene, obj)] += spawned_clusters\n"
        "needs_warm_start(scene) → max_age·T/Δt chu kỳ giả\n"
        "pos hệ ego · vel hệ mặt đất",
        "spray/plume_state.py:291 · :314 · :356",
        "store", "frame t → t+1 → t+2 → t+3 · tan theo xác suất")
s_steps(4, "04 · Update cluster params", None, "Cập nhật cụm",
        "Mỗi 0,1 s: cập nhật vận tốc, vị trí, tuổi, rồi cho cụm tan theo xác suất.",
        ["Gió 2 m/s từ 208°", "Drag C = −0,15 m⁻¹", "Vị trí cập nhật trong hệ ego",
         "Tan: P = e^(−Δt/T), trần 12·T"],
        "v_air = v_cl − v_wind\n"
        "v_cl ← v_cl + C·(v_air/|v_air|)·|v_air|²·Δt\n"
        "p ← p + (v_cl − v_ego)·Δt",
        "spray/plume_state.py:499 · :538",
        "motion", "v_cluster · v_wind · v_air · sau Δt")
s_steps(5, "05 · Generate spray detections", None, "Sinh detection",
        "Tia LiDAR cắt quả cầu; mỗi tia sinh detection theo xác suất.",
        ["Ray–sphere: giải phương trình bậc hai", "P_det0 lognormal theo từng cụm",
         "Mỗi tia giữ echo mạnh nhất", "SSPP 54.750 tia · nuScenes 36.064 tia"],
        "‖t·d − c‖² = r²\n"
        "P_hit = min(1, P_det0·scale) · e^(−age/T)\n"
        "ln P_det0 ~ N(−2,3; 1,09²)",
        "spray/raycast.py:166 · spray/beam_model.py:68",
        "ray", "LiDAR · miss · miss · hit")
s_steps(6, "06 · Apply attenuation", None, "Suy hao và ghép",
        "Suy hao theo quãng đường trong plume; giữ echo mạnh nhất trên mỗi tia.",
        ["μ = 0,02 m⁻¹", "Áp cho điểm thật phía sau plume",
         "Điểm spray có cường độ 0", "Output = real + detections"],
        "I ← I · e^(−2·μ·L),  μ = 0,02 m⁻¹\n"
        "keep = argmax(score) trên mỗi tia\n"
        "points_out = real_remaining + detections",
        "spray/raycast.py:314 · :600 · spray/plume_transform.py:140",
        "atten", "LiDAR · I giảm theo L · real return")
s10_charts()
s10b_shape()
s10c_fig10()
s11_videos()
s12_pipeline()
s13_normalize()
s14_cache()
s15_ab()
s16_boot()
s17_trainloop()
s18_eval()
s19_metrics()

out = HERE / "Road-Spray-BEVFusion.pptx"
prs.save(out)
print("saved", out, "slides:", len(prs.slides.__iter__.__self__._sldIdLst))
