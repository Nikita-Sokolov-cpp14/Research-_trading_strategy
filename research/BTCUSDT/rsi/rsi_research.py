#!/usr/bin/env python3
"""Base RSI(14) research on BTCUSDT 5m/15m/1h bars built from 1s data."""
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

OUT = ROOT / "out" / "rsi"
OUT.mkdir(parents=True, exist_ok=True)
FEE = 16.0
PERIOD = 14
HORIZONS = (1, 3, 6, 12)
STRATEGY_H = 12


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(avg_loss == 0) & (avg_gain > 0)] = 100
    out[(avg_loss == 0) & (avg_gain == 0)] = 50
    return out


def signals(r: pd.Series, low: float = 30, high: float = 70) -> pd.Series:
    s = pd.Series(0, index=r.index, dtype=int)
    s[(r.shift(1) <= low) & (r > low)] = 1
    s[(r.shift(1) >= high) & (r < high)] = -1
    return s


def svg_plot(bars: pd.DataFrame, r: pd.Series, sig: pd.Series, path: Path) -> None:
    W, H = 2000, 1050
    L, R, T, B = 100, 45, 60, 70
    PW = W - L - R
    PH1, PH2 = 620, 260
    d0, d1 = bars.datetime.min(), bars.datetime.max()
    pmin, pmax = bars.close.min() * 0.95, bars.close.max() * 1.05

    def x_of(t):
        return L + (t - d0).total_seconds() / max((d1 - d0).total_seconds(), 1) * PW

    def y_price(p):
        lo, hi = np.log10(pmin), np.log10(pmax)
        return T + (hi - np.log10(max(p, pmin * 0.5))) / max(hi - lo, 1e-9) * PH1

    def y_rsi(v):
        return T + PH1 + 60 + (100 - v) / 100 * PH2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="DejaVu Sans, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{L}" y="32" font-size="23" font-weight="bold">BTCUSDT 1h — RSI(14) base signals</text>',
        f'<text x="{L}" y="54" font-size="13" fill="#555">long: RSI crosses above 30; short: RSI crosses below 70; fee 16 bps/side</text>',
    ]
    # Price grid
    for v in np.geomspace(pmin, pmax, 6):
        y = y_price(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+PW}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="#444">{int(v/1000)}k</text>')
    pts = " ".join(f"{x_of(r.datetime):.1f},{y_price(r.close):.1f}" for r in bars.itertuples())
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#111827" stroke-width="1.3"/>')
    longs = bars[sig.to_numpy() == 1]
    shorts = bars[sig.to_numpy() == -1]
    for d, color, shape in ((longs, "#2e7d32", "circle"), (shorts, "#c62828", "circle")):
        for row in d.itertuples():
            parts.append(f'<circle cx="{x_of(row.datetime):.1f}" cy="{y_price(row.close):.1f}" r="2.9" fill="{color}"/>')
    # RSI panel
    parts.append(f'<text x="{L}" y="{T+PH1+40}" font-size="14" font-weight="bold">RSI(14)</text>')
    for v in (30, 50, 70):
        y = y_rsi(v)
        dash = "stroke-dasharray=\"5,4\"" if v in (30, 70) else ""
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+PW}" y2="{y:.1f}" stroke="#bbb" {dash}/>')
        parts.append(f'<text x="{L-8}" y="{y+4:.1f}" font-size="11" text-anchor="end" fill="#555">{v}</text>')
    valid = r.notna()
    pts = " ".join(f"{x_of(d):.1f},{y_rsi(v):.1f}" for d, v in zip(bars.loc[valid, "datetime"], r[valid]))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#1565c0" stroke-width="1.2"/>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    base = load_5m()
    specs = [("5m", "5min"), ("15m", "15min"), ("1h", "1h")]
    summary, events = [], []
    for name, rule in specs:
        bars = resample_bars(base, rule)
        r = rsi(bars.close, PERIOD)
        s = signals(r)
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
            bars.assign(rsi=r, signal=s).to_csv(OUT / "rsi_signals_1h.csv", index=False)
            trades.to_csv(OUT / "rsi_trades_1h.csv", index=False)
            svg_plot(bars, r, s, OUT / "rsi_1h.svg")
            print("wrote", OUT / "rsi_1h.svg")
            subprocess.run(["convert", str(OUT / "rsi_1h.svg"), str(OUT / "rsi_1h.png")], check=False)

    sm = pd.DataFrame(summary)
    sm.to_csv(ROOT / "rsi" / "rsi_summary.csv", index=False)
    pd.concat(events).to_csv(ROOT / "rsi" / "rsi_event_horizons.csv", index=False)
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
