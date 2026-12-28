#!/usr/bin/env python3
"""
Pure-Python Vector PDF Figure Generator for Paper XVI
=====================================================
Reads verified JSON outputs from results/ and builds 4 crisp, publication-grade
vector PDF figures in paper/ with zero external plotting dependencies.
"""

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "paper"
OUT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Minimal Clean Vector PDF Canvas
# =============================================================================

class VectorPDF:
    def __init__(self, width=540.0, height=235.0):
        self.w = float(width)
        self.h = float(height)
        self.cmds = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.6):
        self.cmds.append("q")
        if fill is not None:
            self.cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            self.cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.cmds.append("Q")

    def line(self, x1, y1, x2, y2, color=(0, 0, 0), lw=0.8, dash=None):
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w")
        if dash:
            self.cmds.append(f"[{' '.join(str(d) for d in dash)}] 0 d")
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.cmds.append("Q")

    def polyline(self, pts, color=(0, 0, 0), lw=1.4, dash=None):
        if len(pts) < 2:
            return
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w 1 j 1 J")
        if dash:
            self.cmds.append(f"[{' '.join(str(d) for d in dash)}] 0 d")
        x0, y0 = pts[0]
        seg = [f"{x0:.2f} {y0:.2f} m"] + [f"{x:.2f} {y:.2f} l" for x, y in pts[1:]]
        self.cmds.append(" ".join(seg) + " S")
        self.cmds.append("Q")

    def circle(self, cx, cy, r=2.4, fill=(0, 0, 0), stroke=None, lw=0.6):
        k = 0.55228475 * r
        self.cmds.append("q")
        if fill is not None:
            self.cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            self.cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx+r:.2f} {cy:.2f} m "
            f"{cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} c "
            f"{cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} c "
            f"{cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} c "
            f"{cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} c {op}"
        )
        self.cmds.append("Q")

    def text(self, x, y, s, size=8.0, bold=False, color=(0.1, 0.1, 0.1), align="left", rotate=0.0):
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * 0.50
        dx = 0.0 if align == "left" else (-0.5 * est_w if align == "center" else -est_w)
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg")
        if abs(rotate) > 1e-3:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.cmds.append(f"1 0 0 1 {x:.2f} {y:.2f} cm {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} 0 0 cm")
            self.cmds.append(f"BT {font} {size:.2f} Tf {dx:.2f} 0 Td ({self._esc(s)}) Tj ET")
        else:
            self.cmds.append(f"BT {font} {size:.2f} Tf {x+dx:.2f} {y:.2f} Td ({self._esc(s)}) Tj ET")
        self.cmds.append("Q")

    def save(self, path: Path):
        stream = "\n".join(self.cmds).encode("latin-1")
        objs = []
        objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
        objs.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
        objs.append(
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n".encode("latin-1")
        )
        objs.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
        objs.append(b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n")
        objs.append(
            f"6 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        )
        header = b"%PDF-1.4\n"
        offsets = []
        body = bytearray(header)
        for obj in objs:
            offsets.append(len(body))
            body.extend(obj)
        xref_pos = len(body)
        body.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets:
            body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        body.extend(
            f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
        )
        path.write_bytes(bytes(body))


# Colorblind-safe publication palette
C_NAVY = (0.12, 0.27, 0.55)
C_TEAL = (0.05, 0.52, 0.48)
C_RED = (0.78, 0.20, 0.18)
C_ORANGE = (0.85, 0.48, 0.08)
C_PURPLE = (0.48, 0.25, 0.65)
C_GRAY = (0.45, 0.48, 0.52)
C_GRID = (0.88, 0.90, 0.92)


def draw_panel_box(pdf: VectorPDF, x0, y0, pw, ph, title, xlabel, ylabel):
    pdf.rect(x0, y0, pw, ph, fill=(0.99, 0.99, 0.995), stroke=(0.25, 0.25, 0.25), lw=0.7)
    pdf.text(x0 + pw * 0.5, y0 + ph + 7.5, title, size=8.6, bold=True, align="center")
    pdf.text(x0 + pw * 0.5, y0 - 23.0, xlabel, size=7.8, align="center")
    pdf.text(x0 - 30.0, y0 + ph * 0.5, ylabel, size=7.8, align="center", rotate=90.0)


def make_fig1(sgns):
    """Fig 1: SG-NS Convergence (fp64 vs mixed bf16/fp32 vs pure bf16) + 4:1 Wall-Clock Speedup."""
    pdf = VectorPDF(540, 232)

    # Panel A: log10 relative error vs K=2..5
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) SG-NS Convergence (512x128, kappa=1e4)",
                   "Gram-Space Remez Steps K", "log10(Rel. Operator Error)")

    ymin, ymax = -15.0, 1.0
    ks = [2, 3, 4, 5]
    mx = lambda k: x0 + (k - 1.8) / 3.4 * pw
    my = lambda v: y0 + (max(min(v, ymax), ymin) - ymin) / (ymax - ymin) * ph

    for yv in [-14, -10, -6, -2, 0]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv}", size=7.0, align="right")
    for k in ks:
        xx = mx(k)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{k}", size=7.2, align="center")

    acc = sgns["accuracy_512x128_kappa1e4"]
    # Standard Muon NS5 reference line
    muon_y = math.log10(sgns["muon_rect_ns5_ref"]["fp64_rel_err"])
    pdf.line(x0, my(muon_y), x0 + pw, my(muon_y), color=C_GRAY, lw=1.0, dash=[3, 2])
    pdf.text(x0 + 4, my(muon_y) + 3.0, "Std Muon NS(5) ref (0.55)", size=6.4, color=C_GRAY)

    series = [
        ("c=0.10 fp64", acc["c=0.10"], "fp64_rel_err", C_NAVY, None),
        ("c=0.02 fp64", acc["c=0.02"], "fp64_rel_err", C_TEAL, None),
        ("c=0.003 fp64", acc["c=0.003"], "fp64_rel_err", C_ORANGE, None),
        ("c=0.10 bf16/fp32", acc["c=0.10"], "mixed_bf16_fp32_rel_err", C_NAVY, [3, 2]),
        ("c=0.003 bf16/fp32", acc["c=0.003"], "mixed_bf16_fp32_rel_err", C_RED, [3, 2]),
    ]
    for label, d, key, col, dash in series:
        pts = [(mx(k), my(math.log10(max(d[f"K={k}"][key], 1e-15)))) for k in ks]
        pdf.polyline(pts, color=col, lw=1.35, dash=dash)
        for px, py in pts:
            pdf.circle(px, py, r=2.1, fill=col)

    # Compact legend inside bottom-left of Panel A
    lx, ly = x0 + 6, y0 + 6
    pdf.rect(lx, ly, 102, 58, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (label, _, _, col, dash) in enumerate(series):
        yy = ly + 50 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 18, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 22, yy, label, size=6.3)

    # Panel B: Speedup bars across 4:1 Transformer FFN shapes
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Wall-Clock Speedup on 4:1 FFN Shapes",
                   "Matrix Shape (m x n)", "Speedup vs. Baseline (x)")

    ymax_s = 3.2
    my1 = lambda v: y1 + (v / ymax_s) * ph1
    for yv in [0.0, 1.0, 2.0, 3.0]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}x", size=7.0, align="right")
    pdf.line(x1, my1(1.0), x1 + pw1, my1(1.0), color=C_GRAY, lw=0.8, dash=[3, 2])

    shapes = ["512x128", "1024x256", "2048x512"]
    sp = sgns["wall_clock_speed_4to1"]
    bw = 16.0
    for gi, sh in enumerate(shapes):
        cx = x1 + (gi + 0.5) * (pw1 / 3.0)
        vals = [
            (sp[sh]["speedup_sgns4_vs_rect5"], C_NAVY),
            (sp[sh]["speedup_sgns3_vs_rect5"], C_TEAL),
            (sp[sh]["speedup_sgns4_vs_svd"], C_ORANGE),
        ]
        for bi, (v, col) in enumerate(vals):
            bx = cx + (bi - 1.5) * (bw + 2.0) + 1.0
            bh = my1(v) - y1
            pdf.rect(bx, y1, bw, bh, fill=col, stroke=(0.15, 0.15, 0.15), lw=0.4)
            pdf.text(bx + bw * 0.5, y1 + bh + 3.0, f"{v:.2f}x", size=6.2, bold=True, align="center")
        pdf.text(cx, y1 - 11, sh, size=7.1, align="center")

    # Legend top-right of Panel B
    lx2, ly2 = x1 + pw1 - 122, y1 + ph1 - 38
    pdf.rect(lx2, ly2, 118, 34, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col) in enumerate([
        ("SG-NS(4) vs Rect-Muon(5)", C_NAVY),
        ("SG-NS(3) vs Rect-Muon(5)", C_TEAL),
        ("SG-NS(4) vs Exact SVD", C_ORANGE),
    ]):
        yy = ly2 + 24 - idx * 10.0
        pdf.rect(lx2 + 4, yy, 8, 6, fill=col)
        pdf.text(lx2 + 15, yy + 0.5, lab, size=6.2)

    pdf.save(OUT / "fig1_sgns_convergence_and_speedup.pdf")


def make_fig2(mlp):
    """Fig 2: Spectral Gain Profiles + Ill-Conditioned MLP Noise-Pareto Comparison."""
    pdf = VectorPDF(540, 232)

    # Panel A: Spectral gain profiles vs sigma / sigma_MP
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) Spectral Gain Filters vs. MP Noise Edge",
                   "Normalized Singular Value (sigma / sigma_MP)", "Effective Spectral Gain")

    mx = lambda u: x0 + (u / 4.0) * pw
    my = lambda v: y0 + (v / 1.15) * ph
    for yv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.2f}", size=7.0, align="right")
    for xv in [0, 1, 2, 3, 4]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.2, align="center")
    # MP edge vertical line at u=1
    pdf.line(mx(1.0), y0, mx(1.0), y0 + ph, color=C_GRAY, lw=0.8, dash=[3, 2])
    pdf.text(mx(1.0) + 3, y0 + 8, "MP edge", size=6.5, color=C_GRAY)

    us = [4.0 * i / 160.0 for i in range(161)]
    # Muon flat profile = 1
    pdf.polyline([(mx(u), my(1.0)) for u in us], color=C_RED, lw=1.3, dash=[4, 2])
    # BulkBoost two-band step (gain 0.4 below u=1, 1.0 above)
    bb_pts = [(mx(0.0), my(0.4)), (mx(0.99), my(0.4)), (mx(1.01), my(1.0)), (mx(4.0), my(1.0))]
    pdf.polyline(bb_pts, color=C_PURPLE, lw=1.3, dash=[2, 2])
    # Born-Infeld smooth Wiener-BI for alpha_MP = 0.5, 1.0, 2.0
    for alpha, col in [(0.5, C_TEAL), (1.0, C_NAVY), (2.0, C_ORANGE)]:
        pts = [(mx(u), my(u / math.sqrt(u * u + alpha * alpha))) for u in us]
        pdf.polyline(pts, color=col, lw=1.5)

    lx, ly = x0 + pw - 108, y0 + 6
    pdf.rect(lx, ly, 104, 58, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("Muon (flat = 1)", C_RED, [4, 2]),
        ("BulkBoost (step)", C_PURPLE, [2, 2]),
        ("BI-Muon (a=0.5)", C_TEAL, None),
        ("BI-Muon (a=1.0)", C_NAVY, None),
        ("BI-Muon (a=2.0)", C_ORANGE, None),
    ]):
        yy = ly + 50 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 18, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 22, yy, lab, size=6.3)

    # Panel B: High-Noise Ill-Conditioned MLP learning curves (MSE vs step)
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) High-Noise Ill-Cond. MLP (std=0.8, B=16)",
                   "Training Step", "Test MSE (lower is better)")

    hi = mlp["HighNoise_B16"]
    steps = hi["AdamW"]["eval_steps"]
    ymin1, ymax1 = 0.015, 0.036
    mx1 = lambda s: x1 + (s / 500.0) * pw1
    my1 = lambda v: y1 + (max(min(v, ymax1), ymin1) - ymin1) / (ymax1 - ymin1) * ph1

    for yv in [0.016, 0.020, 0.024, 0.028, 0.032]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.3f}", size=6.8, align="right")
    for xv in [0, 100, 200, 300, 400, 500]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv}", size=7.0, align="center")

    curves = [
        ("Muon (0.0202)", "Muon (Rect NS5)", C_RED, [3, 2]),
        ("Immediate MP-BI", "Immediate MP-BI (a=1)", C_PURPLE, [2, 2]),
        ("AdamW (0.0177)", "AdamW", C_GRAY, None),
        ("Sched MP-BI a=2", "Sched MP-BI (a=2.0)", C_TEAL, None),
        ("Sched MP-BI a=3", "Sched MP-BI (a=3.0)", C_NAVY, None),
    ]
    for lab, key, col, dash in curves:
        ys = hi[key]["mean_curve"]
        pts = [(mx1(s), my1(y)) for s, y in zip(steps, ys)]
        pdf.polyline(pts, color=col, lw=1.4, dash=dash)

    lx2, ly2 = x1 + pw1 - 114, y1 + ph1 - 62
    pdf.rect(lx2, ly2, 110, 58, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, key, col, dash) in enumerate(curves):
        yy = ly2 + 50 - idx * 10.5
        val = hi[key]["test_mse"]
        short = lab.split("(")[0].strip()
        pdf.line(lx2 + 4, yy + 2, lx2 + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx2 + 19, yy, f"{short} ({val:.4f})", size=6.0)

    pdf.save(OUT / "fig2_spectral_filter_and_mlp_pareto.pdf")


def make_fig3(lm):
    """Fig 3: 2-Layer Causal Transformer LM Learning Curves + Immediate vs Scheduled Ablation."""
    pdf = VectorPDF(540, 232)

    # Panel A: Clean Pretrain Transformer LM validation loss curves
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) 2-Layer Causal Transformer LM (Clean B=32)",
                   "Training Step", "Validation Cross-Entropy Loss")

    cl = lm["Clean_Pretrain_B32"]
    steps = cl["AdamW"]["eval_steps"]
    ymin, ymax = 0.62, 1.50
    mx = lambda s: x0 + (s / 260.0) * pw
    my = lambda v: y0 + (max(min(v, ymax), ymin) - ymin) / (ymax - ymin) * ph

    for yv in [0.65, 0.80, 1.00, 1.20, 1.40]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.2f}", size=7.0, align="right")
    for xv in [0, 60, 120, 180, 240]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.0, align="center")

    curves = [
        ("AdamW", "AdamW", C_GRAY, None),
        ("Muon NS(5)", "Muon (Rect NS5)", C_RED, [3, 2]),
        ("BulkBoost SVD", "BulkBoost (SVD)", C_PURPLE, [2, 2]),
        ("Sched MP-BI a=2", "Sched MP-BI (a=2.0)", C_TEAL, None),
        ("Sched MP-BI a=3", "Sched MP-BI (a=3.0)", C_NAVY, None),
    ]
    for lab, key, col, dash in curves:
        pts = [(mx(s), my(y)) for s, y in zip(steps, cl[key]["mean_curve"])]
        pdf.polyline(pts, color=col, lw=1.4, dash=dash)

    lx, ly = x0 + pw - 116, y0 + ph - 62
    pdf.rect(lx, ly, 112, 58, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, key, col, dash) in enumerate(curves):
        yy = ly + 50 - idx * 10.5
        val = cl[key]["val_loss"]
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 19, yy, f"{lab} ({val:.4f})", size=6.0)

    # Panel B: Bar chart of final Clean LM Val Loss (zoomed 0.62..0.71) with +/- 1 std error bars
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Final Clean LM Loss & Phase Ablation",
                   "Optimizer", "Final Validation Loss (3 seeds)")

    ymin1, ymax1 = 0.62, 0.705
    my1 = lambda v: y1 + (max(min(v, ymax1), ymin1) - ymin1) / (ymax1 - ymin1) * ph1
    for yv in [0.62, 0.64, 0.66, 0.68, 0.70]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.2f}", size=7.0, align="right")

    bars = [
        ("AdamW", "AdamW", C_GRAY),
        ("Muon", "Muon (Rect NS5)", C_RED),
        ("Imm-BI", "Immediate MP-BI (a=1)", C_ORANGE),
        ("BulkB", "BulkBoost (SVD)", C_PURPLE),
        ("Sch a=2", "Sched MP-BI (a=2.0)", C_TEAL),
        ("Sch a=3", "Sched MP-BI (a=3.0)", C_NAVY),
    ]
    bw = 23.0
    gap = (pw1 - len(bars) * bw) / (len(bars) + 1)
    for idx, (short, key, col) in enumerate(bars):
        v = cl[key]["val_loss"]
        sd = cl[key]["std"]
        bx = x1 + gap + idx * (bw + gap)
        bh = my1(v) - y1
        pdf.rect(bx, y1, bw, bh, fill=col, stroke=(0.15, 0.15, 0.15), lw=0.4)
        # Error bar
        cx = bx + bw * 0.5
        ey_lo, ey_hi = my1(v - sd), my1(v + sd)
        pdf.line(cx, ey_lo, cx, ey_hi, color=(0.1, 0.1, 0.1), lw=0.8)
        pdf.line(cx - 3, ey_lo, cx + 3, ey_lo, color=(0.1, 0.1, 0.1), lw=0.8)
        pdf.line(cx - 3, ey_hi, cx + 3, ey_hi, color=(0.1, 0.1, 0.1), lw=0.8)
        pdf.text(cx, ey_hi + 2.5, f"{v:.3f}", size=6.0, bold=True, align="center")
        pdf.text(cx, y1 - 11, short, size=6.5, align="center")

    pdf.save(OUT / "fig3_transformer_lm_curves_and_ablation.pdf")


def make_fig4(rl, sgns):
    """Fig 4: High-Variance Policy-Gradient RL Curves + Theoretical FLOP Scaling vs Aspect Ratio."""
    pdf = VectorPDF(540, 232)

    # Panel A: Policy-Gradient RL learning curves
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) High-Variance Policy-Gradient RL (REINFORCE)",
                   "Policy Update Step", "Expected Evaluation Reward E[R]")

    steps = rl["AdamW"]["eval_steps"]
    ymin, ymax = 0.54, 0.85
    mx = lambda s: x0 + (s / 500.0) * pw
    my = lambda v: y0 + (max(min(v, ymax), ymin) - ymin) / (ymax - ymin) * ph

    for yv in [0.55, 0.65, 0.75, 0.85]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.2f}", size=7.0, align="right")
    for xv in [0, 100, 200, 300, 400, 500]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.0, align="center")

    # Oracle ceiling line
    r_opt = rl["oracle_reward"]
    pdf.line(x0, my(r_opt), x0 + pw, my(r_opt), color=C_GRAY, lw=0.9, dash=[3, 2])
    pdf.text(x0 + 4, my(r_opt) - 8.5, f"Oracle ceiling ({r_opt:.3f})", size=6.3, color=C_GRAY)

    curves = [
        ("AdamW", "AdamW", C_GRAY, None),
        ("BulkBoost SVD", "BulkBoost (SVD)", C_PURPLE, [2, 2]),
        ("Muon NS(5)", "Muon (Rect NS5)", C_RED, [3, 2]),
        ("Sched MP-BI a=0.5", "Sched MP-BI (a=0.5)", C_NAVY, None),
    ]
    for lab, key, col, dash in curves:
        pts = [(mx(s), my(y)) for s, y in zip(steps, rl[key]["mean_curve"])]
        pdf.polyline(pts, color=col, lw=1.4, dash=dash)

    lx, ly = x0 + pw - 116, y0 + 6
    pdf.rect(lx, ly, 112, 48, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, key, col, dash) in enumerate(curves):
        yy = ly + 39 - idx * 10.5
        val = rl[key]["expected_reward"]
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 19, yy, f"{lab} ({val:.4f})", size=6.0)

    # Panel B: Theoretical FLOP Speedup vs Matrix Aspect Ratio m/n
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) SG-NS(4) FLOP Speedup vs. Aspect Ratio",
                   "Matrix Aspect Ratio (m / n)", "FLOP Speedup over Rect-Muon(5)")

    ac = sgns["flop_ratio_vs_aspect"]
    ymin1, ymax1 = 0.5, 4.5
    mx1 = lambda r: x1 + ((r - 1.0) / 7.0) * pw1
    my1 = lambda v: y1 + (max(min(v, ymax1), ymin1) - ymin1) / (ymax1 - ymin1) * ph1

    for yv in [1.0, 2.0, 3.0, 4.0]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}x", size=7.0, align="right")
    for xv in [1, 2, 4, 6, 8]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv}:1", size=7.0, align="center")
    pdf.line(x1, my1(1.0), x1 + pw1, my1(1.0), color=C_GRAY, lw=0.8, dash=[3, 2])

    pts_std = [(mx1(d["aspect_ratio_m_over_n"]), my1(d["theoretical_speedup"])) for d in ac]
    pts_sym = [(mx1(d["aspect_ratio_m_over_n"]), my1(d["theoretical_speedup_sym"])) for d in ac]
    pdf.polyline(pts_std, color=C_NAVY, lw=1.5)
    pdf.polyline(pts_sym, color=C_TEAL, lw=1.5, dash=[4, 2])
    for px, py in pts_std:
        pdf.circle(px, py, r=2.2, fill=C_NAVY)
    for px, py in pts_sym:
        pdf.circle(px, py, r=2.2, fill=C_TEAL)

    # Measured 4:1 CPU marker
    meas = sgns["wall_clock_speed_4to1"]["1024x256"]["speedup_sgns4_vs_rect5"]
    pdf.circle(mx1(4.0), my1(meas), r=3.2, fill=C_RED, stroke=(0.1, 0.1, 0.1), lw=0.6)
    pdf.text(mx1(4.0) + 6, my1(meas) - 2, f"Measured 4:1 ({meas:.2f}x)", size=6.3, bold=True, color=C_RED)

    lx2, ly2 = x1 + 6, y1 + ph1 - 38
    pdf.rect(lx2, ly2, 126, 34, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    pdf.line(lx2 + 4, ly2 + 26, lx2 + 18, ly2 + 26, color=C_NAVY, lw=1.5)
    pdf.text(lx2 + 22, ly2 + 24, "Standard GEMM FLOPs", size=6.2)
    pdf.line(lx2 + 4, ly2 + 15, lx2 + 18, ly2 + 15, color=C_TEAL, lw=1.5, dash=[4, 2])
    pdf.text(lx2 + 22, ly2 + 13, "SYRK/SYMM Gram FLOPs", size=6.2)
    pdf.circle(lx2 + 11, ly2 + 5, r=2.4, fill=C_RED)
    pdf.text(lx2 + 22, ly2 + 3, "Measured 1024x256 CPU", size=6.2)

    pdf.save(OUT / "fig4_rl_policy_gradient_and_scaling.pdf")


def main():
    sgns = json.loads((RES / "sgns_numerical_speed.json").read_text())
    mlp = json.loads((RES / "mlp_noise_pareto.json").read_text())
    lm = json.loads((RES / "transformer_lm_audit.json").read_text())
    rl = json.loads((RES / "rl_policy_gradient_audit.json").read_text())

    make_fig1(sgns)
    make_fig2(mlp)
    make_fig3(lm)
    make_fig4(rl, sgns)
    for fn in [
        "fig1_sgns_convergence_and_speedup.pdf",
        "fig2_spectral_filter_and_mlp_pareto.pdf",
        "fig3_transformer_lm_curves_and_ablation.pdf",
        "fig4_rl_policy_gradient_and_scaling.pdf",
    ]:
        p = OUT / fn
        print(f"Generated {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
