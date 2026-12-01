#!/usr/bin/env python3
"""Year-by-year performance of flat candidates on the OOS windows.

For every validated candidate (long/short, strict/relaxed) splits the OOS
trades by entry year and reports 2024 / 2025 / 2026 net.

Filters for the shortlist:
  - at least MIN_2026 trades in 2026
  - net_2026 > 0
  - net_2025 >= 0 and net_2024 >= 0

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/flat/yearly_candidates.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TARGET = "flat_20250802_20250920"
MIN_2026 = 8

PARAM_COLS = ["interval_sec", "window_size", "sigma", "signal_mode", "pz_weight",
              "intz_weight", "confirm_intervals", "take_profit", "stop_loss"]


def max_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def load_params() -> pd.DataFrame:
    frames = []
    for d in ("long", "short"):
        for tag in ("candidates", "candidates_relaxed"):
            p = HERE / d / "results" / f"{tag}.csv"
            x = pd.read_csv(p)
            x["direction"] = d
            frames.append(x[["direction", "config"] + PARAM_COLS])
    return pd.concat(frames).drop_duplicates(["direction", "config"]).reset_index(drop=True)


def load_trades() -> pd.DataFrame:
    frames = []
    for d in ("long", "short"):
        for tag in ("candidates", "candidates_relaxed"):
            p = HERE / d / "results" / f"trades_{tag}.csv"
            if not p.exists():
                continue
            x = pd.read_csv(p)
            x["direction"] = d
            frames.append(x)
    t = pd.concat(frames)
    t = t[t.window != TARGET].copy()
    t["year"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
    return t.drop_duplicates(["direction", "config", "window", "entry_ts"])


def main() -> None:
    params = load_params()
    trades = load_trades()
    rows = []
    for (d, cfg), g in trades.groupby(["direction", "config"]):
        g = g.sort_values("entry_ts")
        pnl = g.pnl_pct.to_numpy(float)
        wins, losses = pnl[pnl > 0], pnl[pnl < 0]
        gp, gl = float(wins.sum()), float(-losses.sum())
        wnet = g.groupby("window").pnl_pct.sum()
        eq = np.r_[0.0, np.cumsum(pnl)]
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
        row = {
            "direction": d, "config": cfg,
            "trades": len(pnl),
            "net": round(float(pnl.sum()), 2),
            "pf": round(gp / gl, 2) if gl else np.nan,
            "dd": round(dd, 2),
            "max_losses": max_streak(pnl),
            "positive_windows": int((wnet > 0).sum()),
            "windows": int(len(wnet)),
        }
        for y in (2024, 2025, 2026):
            part = g[g.year == y]
            row[f"trades_{y}"] = len(part)
            row[f"net_{y}"] = round(float(part.pnl_pct.sum()), 2)
        y26 = g[g.year == 2026]
        row["windows_2026"] = int(y26.window.nunique())
        row["positive_windows_2026"] = int((y26.groupby("window").pnl_pct.sum() > 0).sum())
        rows.append(row)
    df = pd.DataFrame(rows).merge(params, on=["direction", "config"], how="left")
    df.to_csv(OUT / "yearly_candidates.csv", index=False)

    f = df[(df.trades_2026 >= MIN_2026) & (df.net_2026 > 0) &
           (df.net_2025 >= 0) & (df.net_2024 >= 0)].copy()
    f = f.sort_values(["net_2026", "net"], ascending=False)
    pd.set_option("display.width", 340)
    pd.set_option("display.max_columns", 40)
    cols = ["direction", "config", "trades", "net", "pf", "dd", "max_losses",
            "net_2024", "net_2025", "net_2026", "trades_2026",
            "positive_windows_2026", "windows_2026", "positive_windows"]
    print(f"eligible: {len(f)} of {len(df)}")
    print(f[f.trades_2026 >= MIN_2026].head(20)[cols].to_string(index=False))
    print("\n--- top-10 by 2026 net with zero/positive other years ---")
    print(f.head(10)[cols].to_string(index=False))
    f.to_csv(OUT / "yearly_shortlist.csv", index=False)


if __name__ == "__main__":
    main()
