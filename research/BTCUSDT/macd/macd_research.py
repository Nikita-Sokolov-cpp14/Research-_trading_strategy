#!/usr/bin/env python3
"""Base MACD(12,26,9) research on BTCUSDT 5m/15m/1h bars from 1s data."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from market_data import load_5m, resample_bars  # noqa: E402
from indicator_eval import event_stats, fixed_horizon_strategy  # noqa: E402

OUT = ROOT / "out" / "macd"
OUT.mkdir(parents=True, exist_ok=True)
FEE = 16.0
HORIZONS = (1, 3, 6, 12)
STRATEGY_H = 12


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist


def signals(line: pd.Series, sig: pd.Series) -> pd.Series:
    s = pd.Series(0, index=line.index, dtype=int)
    s[(line.shift(1) <= sig.shift(1)) & (line > sig)] = 1
    s[(line.shift(1) >= sig.shift(1)) & (line < sig)] = -1
    return s


def svg_plot(bars: pd.DataFrame, line: pd.Series, sig: pd.Series, hist: pd.Series,
             signal: pd.Series, path: Path) -> None:
    W, H = 2000, 1100
    L, R, T, B = 100, 45, 60, 70
    PW = W - L - R
    PH1, PH2 = 600, 300
    d0, d1 = bars.datetime.min(), bars.datetime.max()
    pmin, pmax = bars.close.min() * 0.95, bars.close.max() * 1.05

    def x_of(t):
        return L + (t - d0).total_seconds() / max((d1 - d0).total_seconds(), 1) * PW

    def y_price(p):
        lo, hi = np.log10(pmin), np.log10(pmax)
        return T + (hi - np.log10(max(p, pmin * 0.5))) / max(hi - lo, 1e-9) * PH1

    macd_min = min(float(np.nanmin(hist)), float(np.nanmin(line)), float(np.nanmin(sig)))
    macd_max = max(float(np.nanmax(hist)), float(np.nanmax(line)), float(np.nanmax(sig)))
    pad = (macd_max - macd_min) * 0.08 or 1.0
    macd_min -= pad
    macd_max += pad

    def y_macd(v):
        return T + PH1 + 60 + (macd_max - v) / max(macd_max - macd_min, 1e-9) * PH2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="DejaVu Sans, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{L}" y="32" font-size="23" font-weight="bold">BTCUSDT 1h — MACD(12,26,9) base signals</text>',
        f'<text x="{L}" y="54" font-size="13" fill="#555">long: MACD crosses above signal; short: crosses below; fee 16 bps/side</text>',
    ]
    for v in np.geomspace(pmin, pmax, 6):
        y = y_price(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+PW}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="#444">{int(v/1000)}k</text>')
    pts = " ".join(f"{x_of(r.datetime):.1f},{y_price(r.close):.1f}" for r in bars.itertuples())
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#111827" stroke-width="1.3"/>')
    longs = bars[signal.to_numpy() == 1]
    shorts = bars[signal.to_numpy() == -1]
    for d, color in ((longs, "#2e7d32"), (shorts, "#c62828")):
        for row in d.itertuples():
            parts.append(f'<circle cx="{x_of(row.datetime):.1f}" cy="{y_price(row.close):.1f}" r="2.8" fill="{color}"/>')
    # MACD panel
    parts.append(f'<text x="{L}" y="{T+PH1+40}" font-size="14" font-weight="bold">MACD</text>')
    parts.append(f'<line x1="{L}" y1="{y_macd(0):.1f}" x2="{L+PW}" y2="{y_macd(0):.1f}" stroke="#999"/>')
    for v in (macd_min, 0, macd_max):
        y = y_macd(v)
        parts.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="10" text-anchor="end" fill="#555">{v:.0f}</text>')
    # histogram bars (thin)
    for d, v in zip(bars.datetime, hist):
        if not np.isfinite(v):
            continue
        y0, y1 = y_macd(0), y_macd(v)
        color = "#90a4ae" if v >= 0 else "#b0bec5"
        parts.append(f'<line x1="{x_of(d):.1f}" y1="{y0:.1f}" x2="{x_of(d):.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="1"/>')
    points_line = " ".join(f"{x_of(d):.1f},{y_macd(v):.1f}" for d, v in zip(bars.datetime, line) if np.isfinite(v))
    points_sig = " ".join(f"{x_of(d):.1f},{y_macd(v):.1f}" for d, v in zip(bars.datetime, sig) if np.isfinite(v))
    parts.append(f'<polyline points="{points_line}" fill="none" stroke="#1565c0" stroke-width="1.2"/>')
    parts.append(f'<polyline points="{points_sig}" fill="none" stroke="#ef6c00" stroke-width="1.2"/>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    base = load_5m()
    specs = [("5m", "5min"), ("15m", "15min"), ("1h", "1h")]
    summary, events = [], []
    for name, rule in specs:
        bars = resample_bars(base, rule)
        line, sig, hist = macd(bars.close)
        s = signals(line, sig)
        ev = event_stats(bars, s, HORIZONS, FEE)
        ev.insert(0, "timeframe", name)
        events.append(ev)
        st, trades = fixed_horizon_strategy(bars, s, STRATEGY_H, FEE)
        row = {"timeframe": name, "bars": len(bars),
               "long_signals": int((s == 1).sum()), "short_signals": int((s == -1).sum())}
        row.update({f"event_{k}": v for k, v in ev[ev.horizon_bars == STRATEGY_H].iloc[0].items()
                    if k not in ("horizon_bars",)})
        row.update({f"strategy_{k}": v for k, v in st.items()})
        summary.append(row)
        if name == "1h":
            bars.assign(macd=line, macd_signal=sig, macd_hist=hist, signal=s).to_csv(
                OUT / "macd_signals_1h.csv", index=False)
            trades.to_csv(OUT / "macd_trades_1h.csv", index=False)
            svg_plot(bars, line, sig, hist, s, OUT / "macd_1h.svg")
            print("wrote", OUT / "macd_1h.svg")
            subprocess.run(["convert", str(OUT / "macd_1h.svg"), str(OUT / "macd_1h.png")], check=False)

    sm = pd.DataFrame(summary)
    sm.to_csv(ROOT / "macd" / "macd_summary.csv", index=False)
    pd.concat(events).to_csv(ROOT / "macd" / "macd_event_horizons.csv", index=False)
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
