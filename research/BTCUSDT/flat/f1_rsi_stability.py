#!/usr/bin/env python3
"""Stability of F1 with each RSI filter on the flat OOS windows.

Reads research/BTCUSDT/flat/rsi/rsi_trades.csv (variant F1_long), drops the selection
window, and compares:
  - losing trades: count, share, max consecutive
  - PF, expectancy, max drawdown
  - profit concentration (top-3 / top-5, ex-best window)
  - bootstrap P(net <= 0)

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/flat/f1_rsi_stability.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TARGET = "flat_20250802_20250920"
TRADES = HERE / "rsi/rsi_trades.csv"
OUT = HERE / "results"

FILTERS = ["none", "rsi<50 5m", "rsi<50 15m", "rsi>50 15m", "rsi>50 5m"]


def max_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> None:
    t = pd.read_csv(TRADES)
    t = t[(t.variant == "F1_long") & (t.window != TARGET)]
    rows = []
    for flt in FILTERS:
        g = t[t["filter"] == flt].sort_values("entry_ts").reset_index(drop=True)
        if g.empty:
            continue
        pnl = g.pnl_pct.to_numpy(float)
        n = len(pnl)
        wins, losses = pnl[pnl > 0], pnl[pnl < 0]
        gp, gl = float(wins.sum()), float(-losses.sum())
        top = np.sort(pnl)[::-1]
        win_net = g.groupby("window").pnl_pct.sum().sort_values(ascending=False)
        rng = np.random.default_rng(11)
        boots = np.array([rng.choice(pnl, n, replace=True).sum() for _ in range(5000)])
        rows.append({
            "filter": flt,
            "trades": n,
            "losses": int(len(losses)),
            "loss_share_pct": round(len(losses) / n * 100, 1),
            "wins": int(len(wins)),
            "win_rate": round(len(wins) / n * 100, 1),
            "net": round(float(pnl.sum()), 2),
            "expectancy": round(float(pnl.mean()), 3),
            "pf": round(gp / gl, 2) if gl else np.nan,
            "max_loss_streak": max_streak(pnl),
            "top3": round(float(top[:3].sum()), 2),
            "top3_share_pct": round(float(top[:3].sum()) / float(pnl.sum()) * 100, 1),
            "net_ex_top3": round(float(pnl.sum() - top[:3].sum()), 2),
            "net_ex_top5": round(float(pnl.sum() - top[:5].sum()), 2),
            "tp_n": int((g.exit_reason == "tp").sum()),
            "sl_n": int((g.exit_reason == "sl").sum()),
            "timeout_n": int((g.exit_reason == "timeout").sum()),
            "positive_windows": int((win_net > 0).sum()),
            "windows_traded": int(len(win_net)),
            "best_window": win_net.index[0] if len(win_net) else "",
            "best_window_net": round(float(win_net.iloc[0]), 2) if len(win_net) else 0.0,
            "net_ex_best_window": round(float(pnl.sum() - win_net.iloc[0]), 2) if len(win_net) else 0.0,
            "net_ex_best3_windows": round(float(pnl.sum() - win_net.iloc[:3].sum()), 2) if len(win_net) else 0.0,
            "boot_p5": round(float(np.percentile(boots, 5)), 2),
            "boot_p50": round(float(np.percentile(boots, 50)), 2),
            "boot_p_le_0": round(float((boots <= 0).mean() * 100), 1),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "f1_rsi_stability.csv", index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
