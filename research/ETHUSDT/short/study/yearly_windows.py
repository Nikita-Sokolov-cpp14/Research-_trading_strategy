#!/usr/bin/env python3
"""Per-window and yearly PnL for the selected ETH short variants.

Outputs:
  results/windows_yearly.csv   - net % per window per variant
  results/yearly_summary.csv   - net/trades by entry year (OOS and all windows)

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/study/yearly_windows.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TARGET = "short_20260125_20260222"

CONFIGS = {
    "V1_tp5_sl0.5": "300s_w360_s1.5_rev_p1i1c1_tp5_sl0.5",
    "V2_tp3_sl0.75": "300s_w360_s1.5_rev_p1i1c1_tp3_sl0.75",
    "V3_c0_tp3_sl0.75": "300s_w360_s1.5_rev_p1i1c0_tp3_sl0.75",
    "V4_tp5_sl0.75": "300s_w360_s1.5_rev_p1i1c1_tp5_sl0.75",
}
RSI_VARIANT = "V4_tp5_sl0.75"
RSI_FILTER = "rsi<50 5m"


def main() -> None:
    trades = pd.read_csv(RES / "trades_candidates_relaxed.csv")
    trades["year"] = pd.to_datetime(trades.entry_ts, unit="ms", utc=True).dt.year
    frames = {}
    for name, cfg in CONFIGS.items():
        frames[name] = trades[trades.config == cfg].copy()

    rsi = pd.read_csv(HERE / "rsi/rsi_trades.csv")
    rsi = rsi[(rsi.variant == RSI_VARIANT) & (rsi["filter"] == RSI_FILTER)].copy()
    rsi["year"] = pd.to_datetime(rsi.entry_ts, unit="ms", utc=True).dt.year
    frames["V4_rsi50_5m"] = rsi

    # per-window net and trades
    windows = sorted(trades.window.unique())
    net = {}
    cnt = {}
    for name, g in frames.items():
        net[name] = g.groupby("window").pnl_pct.sum().reindex(windows, fill_value=0).round(2)
        cnt[name] = g.groupby("window").size().reindex(windows, fill_value=0)
    net_df = pd.DataFrame(net)
    cnt_df = pd.DataFrame(cnt)
    net_df.index.name = "window"
    net_df["is_selection"] = net_df.index == TARGET
    net_df.to_csv(RES / "windows_yearly.csv")

    # yearly: OOS only and all windows
    rows = []
    for name, g in frames.items():
        for scope, part in (("OOS", g[g.window != TARGET]), ("all", g)):
            for y, h in part.groupby("year"):
                rows.append({"variant": name, "scope": scope, "year": int(y),
                             "trades": len(h), "net": round(float(h.pnl_pct.sum()), 2)})
    yearly = pd.DataFrame(rows)
    yearly.to_csv(RES / "yearly_summary.csv", index=False)

    pd.set_option("display.width", 260)
    print("=== net % by window ===")
    print(net_df.to_string())
    print("\n=== trades by window ===")
    print(cnt_df.to_string())
    print("\n=== yearly (OOS = target excluded) ===")
    print(yearly.pivot_table(index="variant", columns=["scope", "year"],
                             values="net", aggfunc="sum").to_string())
    print("\n=== yearly trades ===")
    print(yearly.pivot_table(index="variant", columns=["scope", "year"],
                             values="trades", aggfunc="sum").to_string())


if __name__ == "__main__":
    main()
