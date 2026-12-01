#!/usr/bin/env python3
"""Build long-regime candidate lists from the walk-forward summary.

Strict   (main): RR >= 3, >= 8 test trades, pooled test net > 0,
                 max consecutive losses <= 3 per fold, PF >= 1.2.
Relaxed  (fallback): RR >= 3, >= 6 trades, net > 0, PF >= 1.2, streak <= 5.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WF = HERE / "wf"
OUT = HERE / "results"
PARAMS = ["interval_sec", "window_size", "sigma", "signal_mode", "pz_weight",
          "intz_weight", "confirm_intervals", "take_profit", "stop_loss", "max_hold_sec"]


def cid(r) -> str:
    return (f"{int(r.interval_sec)}s_w{int(r.window_size)}_s{r.sigma:g}_"
            f"{r.signal_mode[:3]}_p{r.pz_weight:g}i{r.intz_weight:g}c{int(r.confirm_intervals)}_"
            f"tp{r.take_profit*100:g}_sl{r.stop_loss*100:g}_h{int(r.max_hold_sec/3600)}h")


def main() -> None:
    wf = Path(sys.argv[1]) if len(sys.argv) > 1 else WF
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(wf / "pooled_test_summary.csv")
    p["rr"] = p.take_profit / p.stop_loss
    r3 = p.rr >= 3 - 1e-9

    strict = p[r3 & (p.trades >= 8) & (p.net > 0) &
               (p.max_losses <= 3) & (p.pf >= 1.2)].copy()
    relaxed = p[r3 & (p.trades >= 6) & (p.net > 0) &
                (p.pf >= 1.2) & (p.max_losses <= 5)].copy()

    cols = ["config"] + PARAMS + ["rr", "trades", "net", "expectancy", "pf", "dd",
                                  "max_losses", "fold_net_min", "fold_net_max", "pos_folds"]
    for name, frame in (("candidates", strict), ("candidates_relaxed", relaxed)):
        frame["config"] = frame.apply(cid, axis=1)
        frame[cols].sort_values(["net"], ascending=False).to_csv(
            out / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} -> {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
