#!/usr/bin/env python3
"""Generate a clean, zero-dependency log-log SVG plot of Fixed-Domain Engine energy vs.
Native Boolean NAND energy against work K, marking engine accuracy breakdown and crossovers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    data = json.loads((root / "job_fixed_domain/kaggle-output/fixed_domain_results.json").read_text())
    s = data["summary"]
    gb = data["gate_baselines"]

    planar_keys = [
        "K1_1x1x1",
        "K4_2x2x1",
        "K16_4x4x1",
        "K64_8x8x1_planar",
        "K144_12x12x1_planar",
        "K256_16x16x1_planar",
    ]
    vol3d_keys = ["K64_4x4x4_3d", "K256_8x8x4_3d"]

    planar_pts = [
        (s[k]["K"], s[k]["J_per_run_net"]["mean"], s[k]["within_1pct_dP"], s[k]["exact_bits"])
        for k in planar_keys
    ]
    vol3d_pts = [(s[k]["K"], s[k]["J_per_run_net"]["mean"]) for k in vol3d_keys]

    per_k = gb["native_bool_per_K"]
    nat_per_k = [(per_k[str(k)]["K"], per_k[str(k)]["J_for_K_gates_net"]["mean"]) for k in (1, 4, 16, 64, 144, 256)]

    j_a10 = gb["direct_a10_nand"]["J_per_gate_net"]["mean"]
    j_scalar = gb["native_bool_scalar"]["J_per_gate_net"]["mean"]
    j_packed = gb["native_bool_packed32"]["J_per_gate_net"]["mean"]

    e_engine = sum(p[1] for p in planar_pts[:4]) / 4.0  # 821.38 J/run
    w_cross_a10 = e_engine / j_a10
    w_cross_scalar = e_engine / j_scalar
    w_cross_packed = e_engine / j_packed

    # SVG canvas
    W, H = 980, 580
    ml, mr, mt, mb = 88, 36, 56, 68
    pw, ph = W - ml - mr, H - mt - mb

    logx_min, logx_max = -0.2, 16.5
    logy_min, logy_max = -13.0, 5.5

    def sx(x: float) -> float:
        return ml + (math.log10(x) - logx_min) / (logx_max - logx_min) * pw

    def sy(y: float) -> float:
        return mt + (logy_max - math.log10(y)) / (logy_max - logy_min) * ph

    def clipped_line(slope_j: float) -> tuple[float, float, float, float]:
        # y = slope_j * x -> logy = log10(slope_j) + logx
        ls = math.log10(slope_j)
        x0 = max(10 ** logx_min, 10 ** (logy_min - ls))
        x1 = min(10 ** logx_max, 10 ** (logy_max - ls))
        return sx(x0), sy(slope_j * x0), sx(x1), sy(slope_j * x1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#111827">Fixed-Cost 3D Fluid Engine vs. Native Boolean NAND Energy (Tesla T4 GPU 0)</text>',
        f'<text x="{W/2:.1f}" y="46" text-anchor="middle" font-size="11.5" fill="#4b5563">Fixed 120×132×24 (380,160-node, 1,500-step) fluid domain vs. direct A10 &amp; native Boolean NAND gates (net idle-subtracted, NVML)</text>',
    ]

    # Gridlines & axes
    for lx in range(0, 17, 2):
        x = sx(10 ** lx)
        lines.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#374151">10<tspan baseline-shift="super" font-size="8">{lx}</tspan></text>')
    for ly in range(-12, 6, 3):
        y = sy(10 ** ly)
        lines.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        lines.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#374151">10<tspan baseline-shift="super" font-size="8">{ly}</tspan></text>')

    lines.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#374151" stroke-width="1.3"/>')
    lines.append(f'<text x="{ml + pw/2:.1f}" y="{H-16}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#111827">Work per Run: Gate Answers Computed (K)</text>')
    lines.append(f'<text x="22" y="{mt + ph/2:.1f}" text-anchor="middle" font-size="12.5" font-weight="600" fill="#111827" transform="rotate(-90 22 {mt + ph/2:.1f})">Net GPU Energy per Run (Joules)</text>')

    # Shaded breakdown zone (K >= 144 planar bit errors)
    x_brk = sx(144.0)
    lines.append(f'<rect x="{x_brk:.1f}" y="{mt}" width="{ml+pw-x_brk:.1f}" height="{ph}" fill="#fee2e2" opacity="0.22"/>')

    # Vertical reference lines: K=4 (>1% dP), K=144 (planar bit errors), N_nodes=380,160
    x_k4 = sx(4.0)
    lines.append(f'<line x1="{x_k4:.1f}" y1="{mt}" x2="{x_k4:.1f}" y2="{mt+ph}" stroke="#d97706" stroke-width="1.3" stroke-dasharray="4,4"/>')
    lines.append(f'<text x="{x_k4+5:.1f}" y="{mt+18}" font-size="10.5" fill="#92400e">Levels &gt;1% ΔP (K=4, d=6c)</text>')

    lines.append(f'<line x1="{x_brk:.1f}" y1="{mt}" x2="{x_brk:.1f}" y2="{mt+ph}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x_brk+5:.1f}" y="{mt+36}" font-size="10.5" font-weight="700" fill="#991b1b">Planar bit errors begin</text>')
    lines.append(f'<text x="{x_brk+5:.1f}" y="{mt+50}" font-size="10" fill="#991b1b">(K=144, d=1.0c, 144/576 errs)</text>')

    x_dom = sx(380160.0)
    lines.append(f'<line x1="{x_dom:.1f}" y1="{mt}" x2="{x_dom:.1f}" y2="{mt+ph}" stroke="#6b7280" stroke-width="1.1" stroke-dasharray="2,4"/>')
    lines.append(f'<text x="{x_dom+5:.1f}" y="{mt+ph-12}" font-size="10" fill="#4b5563">Total domain nodes (380,160)</text>')

    # Engine constant horizontal line
    y_eng = sy(e_engine)
    lines.append(f'<line x1="{ml}" y1="{y_eng:.1f}" x2="{ml+pw}" y2="{y_eng:.1f}" stroke="#b91c1c" stroke-width="1.8" stroke-dasharray="8,5" opacity="0.7"/>')
    lines.append(f'<text x="{ml+pw-8}" y="{y_eng-8:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#991b1b">Fixed-domain engine cost (~{e_engine:.0f} J/run)</text>')

    # Measured engine planar polyline & points
    poly_pts = " ".join(f"{sx(k):.1f},{sy(e):.1f}" for k, e, _, _ in planar_pts)
    lines.append(f'<polyline points="{poly_pts}" fill="none" stroke="#991b1b" stroke-width="2.2"/>')
    for k, e, ok1, okb in planar_pts:
        cx, cy = sx(k), sy(e)
        if ok1 and okb:
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#15803d" stroke="#ffffff" stroke-width="1.2"/>')
        elif okb:
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#d97706" stroke="#ffffff" stroke-width="1.2"/>')
        else:
            lines.append(f'<line x1="{cx-5:.1f}" y1="{cy-5:.1f}" x2="{cx+5:.1f}" y2="{cy+5:.1f}" stroke="#dc2626" stroke-width="2.6"/>')
            lines.append(f'<line x1="{cx-5:.1f}" y1="{cy+5:.1f}" x2="{cx+5:.1f}" y2="{cy-5:.1f}" stroke="#dc2626" stroke-width="2.6"/>')

    # 3D volumetric points (diamonds)
    for k, e in vol3d_pts:
        cx, cy = sx(k), sy(e)
        lines.append(f'<polygon points="{cx:.1f},{cy-6:.1f} {cx+6:.1f},{cy:.1f} {cx:.1f},{cy+6:.1f} {cx-6:.1f},{cy:.1f}" fill="#f59e0b" stroke="#111827" stroke-width="1"/>')

    # Direct A10, Native Scalar, Native Packed32 lines
    x0, y0, x1, y1 = clipped_line(j_a10)
    lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="3,3"/>')
    x0, y0, x1, y1 = clipped_line(j_scalar)
    lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#1d4ed8" stroke-width="2.2"/>')
    x0, y0, x1, y1 = clipped_line(j_packed)
    lines.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#0f766e" stroke-width="2.2" stroke-dasharray="9,4,2,4"/>')

    # Direct measured per-K native points
    nat_poly = " ".join(f"{sx(k):.1f},{sy(e):.1f}" for k, e in nat_per_k)
    lines.append(f'<polyline points="{nat_poly}" fill="none" stroke="#1d4ed8" stroke-width="1.5" opacity="0.8"/>')
    for k, e in nat_per_k:
        cx, cy = sx(k), sy(e)
        lines.append(f'<rect x="{cx-3.5:.1f}" y="{cy-3.5:.1f}" width="7" height="7" fill="#1d4ed8" stroke="#ffffff" stroke-width="0.8"/>')

    # Crossover markers
    for wc, col, lbl, dx_off, dy_off in [
        (w_cross_scalar, "#1d4ed8", f"Scalar crossover: {w_cross_scalar:.2e} gates", -165, -34),
        (w_cross_packed, "#0f766e", f"Packed-32 crossover: {w_cross_packed:.2e} gates", -210, 28),
    ]:
        cx, cy = sx(wc), sy(e_engine)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#111827" stroke-width="1.2"/>')
        lines.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+dx_off+75:.1f}" y2="{cy+dy_off:.1f}" stroke="{col}" stroke-width="1.2"/>')
        lines.append(f'<text x="{cx+dx_off:.1f}" y="{cy+dy_off+4:.1f}" font-size="10.5" font-weight="700" fill="{col}">{lbl}</text>')

    # Legend box (bottom right, clean white card)
    lx, ly = ml + pw - 350, mt + ph - 166
    lines.append(f'<rect x="{lx}" y="{ly}" width="340" height="156" rx="5" fill="#ffffff" fill-opacity="0.95" stroke="#d1d5db" stroke-width="1"/>')
    legend_rows = [
        ("circle", "#15803d", "Engine measured: exact bits & <1% ΔP (K=1)"),
        ("circle", "#d97706", "Engine measured: exact bits, >1% ΔP (K=4..64 planar)"),
        ("diamond", "#f59e0b", "Engine 3D packing: exact bits, >1% ΔP (K=64, 256)"),
        ("cross", "#dc2626", "Engine measured: BIT ERRORS (K=144, 256 planar)"),
        ("square", "#1d4ed8", "Native Boolean measured directly at K=1..256"),
        ("line_dot", "#7c3aed", f"Direct A10 law ({j_a10:.2e} J/gate; cross {w_cross_a10:.1e})"),
        ("line_solid", "#1d4ed8", f"Native scalar NAND ({j_scalar:.2e} J/gate)"),
        ("line_dashdot", "#0f766e", f"Native 32-bit packed ({j_packed:.2e} J/gate)"),
    ]
    for idx, (kind, col, text) in enumerate(legend_rows):
        ry = ly + 17 + idx * 18
        if kind == "circle":
            lines.append(f'<circle cx="{lx+16}" cy="{ry-3}" r="4.5" fill="{col}"/>')
        elif kind == "diamond":
            lines.append(f'<polygon points="{lx+16},{ry-8} {lx+21},{ry-3} {lx+16},{ry+2} {lx+11},{ry-3}" fill="{col}" stroke="#111827" stroke-width="0.8"/>')
        elif kind == "cross":
            lines.append(f'<line x1="{lx+12}" y1="{ry-7}" x2="{lx+20}" y2="{ry+1}" stroke="{col}" stroke-width="2.2"/>')
            lines.append(f'<line x1="{lx+12}" y1="{ry+1}" x2="{lx+20}" y2="{ry-7}" stroke="{col}" stroke-width="2.2"/>')
        elif kind == "square":
            lines.append(f'<rect x="{lx+12}" y="{ry-7}" width="8" height="8" fill="{col}"/>')
        elif kind == "line_dot":
            lines.append(f'<line x1="{lx+8}" y1="{ry-3}" x2="{lx+24}" y2="{ry-3}" stroke="{col}" stroke-width="2" stroke-dasharray="3,2"/>')
        elif kind == "line_solid":
            lines.append(f'<line x1="{lx+8}" y1="{ry-3}" x2="{lx+24}" y2="{ry-3}" stroke="{col}" stroke-width="2.2"/>')
        elif kind == "line_dashdot":
            lines.append(f'<line x1="{lx+8}" y1="{ry-3}" x2="{lx+24}" y2="{ry-3}" stroke="{col}" stroke-width="2.2" stroke-dasharray="6,2,2,2"/>')
        lines.append(f'<text x="{lx+31}" y="{ry}" font-size="10" fill="#1f2937">{text}</text>')

    lines.append("</svg>")
    out_svg = root / "engine_vs_native_crossover.svg"
    out_svg.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_svg}")
    print(f"Engine floor: {e_engine:.2f} J/run | Crossovers: A10={w_cross_a10:.3e}, Scalar={w_cross_scalar:.3e}, Packed32={w_cross_packed:.3e}")


if __name__ == "__main__":
    main()
