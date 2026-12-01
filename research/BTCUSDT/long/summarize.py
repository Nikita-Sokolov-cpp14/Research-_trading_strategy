#!/usr/bin/env python3
"""Final tables for the selected long variants (L1, L2, L3).

Outputs:
  results/selected.csv          - selection / other_long / all_long
  results/selected_windows.csv  - per-window net + regime return
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TARGET = "long_20241101_20241212"

IDS = {
    "60s_w60_s2.5_mom_p1i0c0_tp5_sl0.75": "L1",
    "300s_w180_s1.5_rev_p1i0c0_tp2_sl0.625": "L2",
    "60s_w360_s3_rev_p1i1c1_tp2_sl0.625": "L3",
}


def main() -> None:
    agg = pd.read_csv(RES / "aggregate_candidates.csv")
    agg["label"] = agg.config.map(IDS)
    sel = agg[agg.label.notna()].copy()
    sel["order"] = sel.label.map({"L1": 0, "L2": 1, "L3": 2})
    sel.sort_values(["order", "scope"]).to_csv(RES / "selected.csv", index=False)
    print(sel.sort_values(["order", "scope"])[
        ["label", "scope", "rr", "trades", "net", "expectancy", "win_rate",
         "pf", "dd", "max_losses", "other_pos"]].to_string(index=False))

    pw = pd.read_csv(RES / "per_window_candidates.csv")
    pw["label"] = pw.config.map(IDS)
    pw = pw[pw.label.notna()].copy()
    regimes = pd.read_csv(HERE.parent / "out/regime_lsfb/regime_periods_ema_20_100_c3.csv")
    regimes = regimes[regimes.regime == "long"].copy()
    regimes["window"] = ("long_" + pd.to_datetime(regimes.start).dt.strftime("%Y%m%d")
                         + "_" + pd.to_datetime(regimes.end).dt.strftime("%Y%m%d"))
    wide = pw.pivot(index="window", columns="label", values="net")
    wide = wide.join(regimes.set_index("window")[["return_pct", "duration_days"]], how="left")
    wide.to_csv(RES / "selected_windows.csv")
    print("\n=== net PnL by long window ===")
    print(wide.to_string())


if __name__ == "__main__":
    main()
