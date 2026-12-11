#!/usr/bin/env python3
"""Render 1000PEPEUSDT price + ema_20_100_c3 regime bands as SVG and PNG.

Usage:
    PYTHONPATH=research/1000PEPEUSDT/regime_lsfb python3 research/1000PEPEUSDT/regime_lsfb/plot_regime.py
"""
from __future__ import annotations

import subprocess
import sys
import xml.sax.saxutils as esc
from pathlib import Path

import numpy as np
import pandas as pd

from regime_lib import COLORS

HERE = Path(__file__).resolve().parent
OUT = HERE
VARIANT = "ema_20_100_c3"
W, H = 1800, 1000
L, R, T, B = 110, 45, 75, 95
PW, PH = W - L - R, H - T - B


def x_of(date: pd.Timestamp, d0: pd.Timestamp, d1: pd.Timestamp) -> float:
    return L + (date - d0).days / max((d1 - d0).days, 1) * PW


def y_of(price: float, pmin: float, pmax: float) -> float:
    lo, hi = np.log10(pmin), np.log10(pmax)
    v = np.log10(max(price, pmin * 0.5))
    return T + (hi - v) / max(hi - lo, 1e-9) * PH


def main() -> None:
    daily = pd.read_csv(OUT / f"daily_regimes_{VARIANT}.csv", parse_dates=["date"])
    daily["date"] = pd.to_datetime(daily["date"], utc=True)
    periods = pd.read_csv(OUT / f"regime_periods_{VARIANT}.csv", parse_dates=["start", "end"])
    periods["start"] = pd.to_datetime(periods["start"], utc=True)
    periods["end"] = pd.to_datetime(periods["end"], utc=True)
    d0, d1 = daily["date"].min(), daily["date"].max()
    pmin, pmax = daily["close"].min() * 0.95, daily["close"].max() * 1.05

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{L}" y="34" font-size="24" font-weight="bold">1000PEPEUSDT — {esc.escape(VARIANT)}</text>',
        f'<text x="{L}" y="58" font-size="14" fill="#555">daily close, log scale; '
        f'background = causal regime effective for the day (no lookahead)</text>',
    ]

    warm = daily[daily["warmup"]]
    if len(warm):
        x0 = x_of(warm["date"].min(), d0, d1)
        x1 = x_of(warm["date"].max() + pd.Timedelta(days=1), d0, d1)
        parts.append(f'<rect x="{x0:.1f}" y="{T}" width="{max(x1-x0,1):.1f}" height="{PH}" '
                     f'fill="#eeeeee" opacity="0.55"/>')
        parts.append(f'<text x="{x0+4:.1f}" y="{T+18}" font-size="12" fill="#777">warmup</text>')

    for _, r in periods.iterrows():
        x0 = x_of(r["start"], d0, d1)
        x1 = x_of(r["end"] + pd.Timedelta(days=1), d0, d1)
        color = COLORS.get(r["regime"], "#cccccc")
        parts.append(f'<rect x="{x0:.1f}" y="{T}" width="{max(x1-x0,1):.1f}" height="{PH}" '
                     f'fill="{color}" opacity="0.16"/>')

    for v in np.geomspace(pmin, pmax, 7):
        y = y_of(v, pmin, pmax)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+PW}" y2="{y:.1f}" '
                     f'stroke="#dddddd" stroke-width="1"/>')
        parts.append(f'<text x="{L-10}" y="{y+4:.1f}" font-size="12" text-anchor="end" '
                     f'fill="#444">{v:,.0f}</text>')

    cur = pd.Timestamp(year=d0.year, month=1, day=1, tz="UTC")
    while cur <= d1:
        if cur >= d0 and cur.month in (1, 4, 7, 10):
            x = x_of(cur, d0, d1)
            parts.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T+PH}" '
                         f'stroke="#eeeeee" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="{T+PH+22}" font-size="12" text-anchor="middle" '
                         f'fill="#555">{cur.strftime("%Y-%m")}</text>')
        cur += pd.DateOffset(months=1)

    pts = " ".join(f"{x_of(r.date, d0, d1):.1f},{y_of(r.close, pmin, pmax):.1f}"
                   for r in daily.itertuples())
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#111827" stroke-width="1.8"/>')

    sy = T + PH + 38
    parts.append(f'<text x="{L}" y="{sy-6}" font-size="12" fill="#555">regime</text>')
    for _, r in periods.iterrows():
        x0 = x_of(r["start"], d0, d1)
        x1 = x_of(r["end"] + pd.Timedelta(days=1), d0, d1)
        color = COLORS.get(r["regime"], "#cccccc")
        parts.append(f'<rect x="{x0:.1f}" y="{sy}" width="{max(x1-x0,1.1):.1f}" height="18" '
                     f'fill="{color}" opacity="0.9"/>')

    present = [r for r in COLORS if (daily["regime"] == r).any()]
    lx, ly = L + PW - 400, T + 10
    for i, name in enumerate(present):
        color = COLORS[name]
        yy = ly + i * 22
        parts.append(f'<rect x="{lx}" y="{yy}" width="16" height="16" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{lx+23}" y="{yy+13}" font-size="14" fill="#333">{name}</text>')
    parts.append('</svg>')

    svg = OUT / f"price_regimes_{VARIANT}.svg"
    svg.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", svg)
    png = OUT / f"price_regimes_{VARIANT}.png"
    subprocess.run(["convert", str(svg), str(png)], check=False)
    if png.exists():
        print("wrote", png)


if __name__ == "__main__":
    main()
