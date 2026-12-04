#!/usr/bin/env python3
"""Pool the two walk-forward test folds into one per-config summary.

Reads  wf/all_configs_test_metrics.csv
Writes wf/pooled_test_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WF = HERE / "wf"
KEY = ["interval_sec", "window_size", "sigma", "signal_mode", "pz_weight",
       "intz_weight", "confirm_intervals", "take_profit", "stop_loss", "max_hold_sec"]


def pool(g: pd.DataFrame) -> pd.Series:
    n = int(g.test_num_trades.sum())
    win = (g.test_num_trades * g.test_win_rate).sum()
    gp = (g.test_num_trades * g.test_win_rate * g.test_avg_win_pct.clip(lower=0)).sum()
    gl = (g.test_num_trades * (1 - g.test_win_rate) * g.test_avg_loss_pct.abs()).sum()
    net = g.test_net_pnl_pct.sum()
    pf = gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)
    return pd.Series({
        "trades": n,
        "net": net,
        "expectancy": net / n if n else np.nan,
        "win_rate": win / n * 100 if n else np.nan,
        "pf": pf,
        "dd": g.test_max_drawdown_pct.max(),
        "max_losses": int(g.test_max_consecutive_losses.max()),
        "fold_net_min": g.test_net_pnl_pct.min(),
        "fold_net_max": g.test_net_pnl_pct.max(),
        "pos_folds": int((g.test_net_pnl_pct > 0).sum()),
        "time_in_pos": g.test_time_in_pos_pct.mean(),
    })


def main() -> None:
    wf = Path(sys.argv[1]) if len(sys.argv) > 1 else WF
    wf.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(wf / "all_configs_test_metrics.csv")
    pooled = m.groupby(KEY).apply(pool, include_groups=False).reset_index()
    pooled["rr"] = pooled.take_profit / pooled.stop_loss
    pooled.to_csv(wf / "pooled_test_summary.csv", index=False)

    print(f"configs={len(pooled)} rows={len(m)}")
    print(m.groupby("fold")[["test_num_trades", "test_net_pnl_pct"]].sum().to_string())
    r3 = pooled.rr >= 3 - 1e-9
    print(f"RR>=3: {int(r3.sum())}")
    print(f"+ trades>=6 & net>0: {int((r3 & (pooled.trades >= 6) & (pooled.net > 0)).sum())}")
    strict = r3 & (pooled.trades >= 8) & (pooled.net > 0) & \
        (pooled.max_losses <= 3) & (pooled.pf >= 1.2)
    print(f"+ trades>=8 & maxloss<=3 & PF>=1.2: {int(strict.sum())}")
    print(f"+ both folds positive: {int((strict & (pooled.pos_folds == 2)).sum())}")


if __name__ == "__main__":
    main()
