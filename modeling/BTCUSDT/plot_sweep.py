#!/usr/bin/env python3
"""Plot the BTCUSDT limit-order wait-time sweep."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE
SVG = OUT / "sweep_N10.svg"
PNG = OUT / "sweep_N10.png"


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    d = pd.read_csv(HERE / "sweep_N10.csv").sort_values("T")
    base = json.loads((HERE / "summary_market.json").read_text())["combined"]["net"]
    W, H = 1250, 780
    left, right, top = 90, 40, 110
    PW = W - left - right
    A_top, A_h = top + 10, 300
    B_top, B_h = A_top + A_h + 90, 190

    ts = d["T"].to_numpy(float)
    xs = [math.log10(t) for t in ts]
    xmin, xmax = min(xs), max(xs)
    x = lambda t: left + (math.log10(t) - xmin) / (xmax - xmin) * PW

    nets = [d["ALL_net"], d["BTC_F1t3_net"], d["BTC_S1_net"]]
    ymin = min(0.0, min(v.min() for v in nets), base)
    ymax = max(v.max() for v in nets)
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin, ymax = ymin - pad, ymax + pad
    yA = lambda v: A_top + A_h - (v - ymin) / (ymax - ymin) * A_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="38" font-size="22" font-weight="bold">'
             f'BTCUSDT: лимитные ордера, N=10 (1.0 USDT), время ожидания</text>',
             f'<text x="{left}" y="64" font-size="13" fill="#555">'
             f'Базовая линия (рынок/рынок, fee 16 bps): {base:+.2f} п.п. · '
             f'fee лимита 6.4 bps · данные 2024-09-01..2026-11-26</text>']
    if d["ALL_net"].notna().any():
        best = d.loc[d["ALL_net"].idxmax()]
        parts.append(f'<text x="{left}" y="84" font-size="13" fill="#1565c0">'
                     f'Лучшее: T={int(best["T"])} c → {best["ALL_net"]:+.2f} п.п. '
                     f'(PF {best["ALL_pf"]:.3f}, DD {best["ALL_dd"]:.2f}, серия {int(best["ALL_max_losses"])})</text>')

    # panel A grid + baseline
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        yy = yA(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="11" fill="#666" '
                     f'text-anchor="end">{v:.0f}</text>')
    parts.append(f'<line x1="{left}" y1="{yA(base):.1f}" x2="{left+PW}" y2="{yA(base):.1f}" '
                 f'stroke="#c62828" stroke-dasharray="6,4"/>')
    parts.append(f'<text x="{left+PW-5}" y="{yA(base)-6:.1f}" font-size="11" fill="#c62828" '
                 f'text-anchor="end">baseline {base:+.2f}</text>')
    parts.append(f'<text x="{left}" y="{A_top-6}" font-size="13" fill="#333">'
                 f'Net, п.п.: оба конфига (синий), F1t3 (оранжевый), S1 (зелёный)</text>')

    series = [("ALL_net", "#1565c0", 2.6, "оба"),
              ("BTC_F1t3_net", "#ef6c00", 1.7, "F1t3"),
              ("BTC_S1_net", "#2e7d32", 1.7, "S1")]
    for col, color, width, label in series:
        pts = " ".join(f"{x(t):.1f},{yA(v):.1f}" for t, v in zip(ts, d[col]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>')
        for t, v in zip(ts, d[col]):
            parts.append(f'<circle cx="{x(t):.1f}" cy="{yA(v):.1f}" r="2.4" fill="{color}"/>')
    # best point marker
    best = d.loc[d["ALL_net"].idxmax()]
    parts.append(f'<circle cx="{x(best["T"]):.1f}" cy="{yA(best["ALL_net"]):.1f}" r="6" '
                 f'fill="none" stroke="#1565c0" stroke-width="2"/>')

    # panel B: fill rates
    parts.append(f'<text x="{left}" y="{B_top-10}" font-size="13" fill="#333">'
                 f'Доля лимитных исполнений: вход (синий) и выход по TP (оранжевый), %</text>')
    for k in range(0, 101, 25):
        yy = B_top + B_h - k / 100 * B_h
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="11" fill="#666" '
                     f'text-anchor="end">{k}</text>')
    for col, color, label in [("ALL_entry_limit_pct", "#1565c0", "вход"),
                              ("ALL_tp_limit_pct", "#ef6c00", "TP")]:
        pts = " ".join(f"{x(t):.1f},{B_top + B_h - v / 100 * B_h:.1f}"
                       for t, v in zip(ts, d[col]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        for t, v in zip(ts, d[col]):
            parts.append(f'<circle cx="{x(t):.1f}" cy="{B_top + B_h - v / 100 * B_h:.1f}" '
                         f'r="2.2" fill="{color}"/>')

    # x ticks (subset)
    tick_T = [2, 5, 10, 30, 60, 300, 3600]
    for t in tick_T:
        if t < ts.min() or t > ts.max():
            continue
        xx = x(t)
        parts.append(f'<line x1="{xx:.1f}" y1="{A_top}" x2="{xx:.1f}" y2="{B_top+B_h}" '
                     f'stroke="#f0f0f0"/>')
        parts.append(f'<text x="{xx:.1f}" y="{B_top+B_h+22}" font-size="11" fill="#555" '
                     f'text-anchor="middle">{t} c</text>')
    parts.append(f'<text x="{left+PW/2:.1f}" y="{H-18}" font-size="12" fill="#555" '
                 f'text-anchor="middle">время ожидания лимитного ордера, секунды (лог. шкала)</text>')
    parts.append("</svg>")
    SVG.write_text("\n".join(parts))
    subprocess.run(["convert", str(SVG), str(PNG)], check=False)
    print("wrote", SVG, PNG)


if __name__ == "__main__":
    main()
