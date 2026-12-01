#!/usr/bin/env python3
"""Stability check for F1 (long) and F2 (short) on the flat OOS windows.

Reads the trade lists produced by validate_variants.py, drops the selection
window, and reports:
  - profit concentration (net after removing the top 1/2/3/5 trades)
  - dependence on the best window
  - losing streaks
  - per-window table

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/flat/stability.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TARGET = "flat_20250802_20250920"
VARIANTS = {
    "F1_long": dict(file=HERE / "long/results/trades_candidates_relaxed.csv",
                    config="300s_w360_s2_mom_p0i1c0_tp5_sl0.75"),
    "F2_short": dict(file=HERE / "short/results/trades_candidates.csv",
                     config="300s_w180_s2_mom_p1i1c1_tp5_sl0.625"),
}
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)


def max_streak(pnl: np.ndarray, sign: int) -> int:
    best = cur = 0
    for v in pnl:
        if (v < 0) if sign < 0 else (v > 0):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def main() -> None:
    rows, tops = [], []
    for name, spec in VARIANTS.items():
        t = pd.read_csv(spec["file"])
        t = t[(t.config == spec["config"]) & (t.window != TARGET)].copy()
        t = t.sort_values("entry_ts").reset_index(drop=True)
        pnl = t.pnl_pct.to_numpy(float)
        n = len(pnl)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        net = float(pnl.sum())
        gross_profit = float(wins.sum())
        gross_loss = float(-losses.sum())
        top = np.sort(pnl)[::-1]
        best_win = t.groupby("window").pnl_pct.sum().sort_values(ascending=False)
        reasons = t.exit_reason.value_counts().to_dict()
        reason_pnl = t.groupby("exit_reason").pnl_pct.sum().round(2).to_dict()
        rng = np.random.default_rng(7)
        boots = np.array([rng.choice(pnl, size=n, replace=True).sum() for _ in range(5000)])
        row = {
            "variant": name,
            "trades": n,
            "net": round(net, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "pf": round(gross_profit / gross_loss, 2) if gross_loss else np.nan,
            "wins": int(len(wins)),
            "losses": int(len(losses)),
            "win_rate": round(len(wins) / n * 100, 1),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "median_trade": round(float(np.median(pnl)), 2),
            "max_win": round(float(pnl.max()), 2),
            "max_loss": round(float(pnl.min()), 2),
            "max_losing_streak": max_streak(pnl, -1),
            "max_winning_streak": max_streak(pnl, 1),
            "top1": round(float(top[:1].sum()), 2),
            "top2": round(float(top[:2].sum()), 2),
            "top3": round(float(top[:3].sum()), 2),
            "top5": round(float(top[:5].sum()), 2),
            "net_ex_top1": round(net - float(top[:1].sum()), 2),
            "net_ex_top2": round(net - float(top[:2].sum()), 2),
            "net_ex_top3": round(net - float(top[:3].sum()), 2),
            "net_ex_top5": round(net - float(top[:5].sum()), 2),
            "top3_share_of_net_pct": round(float(top[:3].sum()) / net * 100, 1) if net else np.nan,
            "tp_n": int(reasons.get("tp", 0)),
            "sl_n": int(reasons.get("sl", 0)),
            "timeout_n": int(reasons.get("timeout", 0)),
            "tp_pnl": reason_pnl.get("tp", 0.0),
            "sl_pnl": reason_pnl.get("sl", 0.0),
            "timeout_pnl": reason_pnl.get("timeout", 0.0),
            "net_ex_all_tp": round(net - float(t.loc[t.exit_reason == "tp", "pnl_pct"].sum()), 2),
            "boot_p5": round(float(np.percentile(boots, 5)), 2),
            "boot_p50": round(float(np.percentile(boots, 50)), 2),
            "boot_p95": round(float(np.percentile(boots, 95)), 2),
            "boot_p_le_0": round(float((boots <= 0).mean() * 100), 1),
            "positive_windows": int((best_win > 0).sum()),
            "windows_traded": int(len(best_win)),
            "windows_total": 14,
            "net_ex_best_3_windows": round(net - float(best_win.iloc[:3].sum()), 2),
            "best_window": best_win.index[0],
            "best_window_net": round(float(best_win.iloc[0]), 2),
            "net_ex_best_window": round(net - float(best_win.iloc[0]), 2),
        }
        rows.append(row)
        for i, (_, tr) in enumerate(t.nlargest(3, "pnl_pct").iterrows(), start=1):
            tops.append({"variant": name, "rank": i, "window": tr.window,
                         "entry_ts": int(tr.entry_ts), "pnl_pct": round(float(tr.pnl_pct), 2),
                         "hold_h": round(float(tr.hold_sec) / 3600, 1),
                         "exit_reason": tr.exit_reason})
        print(f"\n=== {name}: per-window ===")
        print(best_win.round(2).to_string())

    df = pd.DataFrame(rows).set_index("variant").T
    df.to_csv(OUT / "stability_f1_f2.csv")
    pd.set_option("display.width", 220)
    print("\n=== summary ===")
    print(df.to_string())
    print("\n=== top-3 trades ===")
    print(pd.DataFrame(tops).to_string(index=False))


if __name__ == "__main__":
    main()
