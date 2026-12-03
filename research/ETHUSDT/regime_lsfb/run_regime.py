#!/usr/bin/env python3
"""Causal daily regime labelling for ETHUSDT: ema_20_100_c3 only.

Same logic as research/BTCUSDT/out/regime_lsfb (regime_lib copy).

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/regime_lsfb/run_regime.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from regime_lib import add_features, add_regimes, build_periods, load_daily, summary

HERE = Path(__file__).resolve().parent
DAILY = HERE / "daily_ohlc.csv"
OUT = HERE
VARIANT = "ema_20_100_c3"
CUTOFF = pd.Timestamp("2026-06-30", tz="UTC")


def main() -> None:
    d0 = add_features(load_daily(str(DAILY)))
    d = add_regimes(d0, VARIANT)
    assert (d["warmup"] | (d["regime"] == d["regime_close"].shift(1).fillna("flat"))).all()

    cols = ["date", "open", "high", "low", "close", "vol", "ret1", "ret5", "ret20",
            "ema20", "ema50", "ema100", "ema200", "ema50_slope", "atr14", "dd20", "reb20",
            "er20", "flow20", "warmup", "regime_close", "regime"]
    d[cols].to_csv(OUT / f"daily_regimes_{VARIANT}.csv", index=False)

    periods = build_periods(d, VARIANT)
    periods.to_csv(OUT / f"regime_periods_{VARIANT}.csv", index=False)

    s = summary(d, periods, VARIANT)
    # causality: labels before CUTOFF must be identical without future data
    dt = d0[d0["date"] <= CUTOFF].copy()
    dtr = add_regimes(dt, VARIANT)
    full = d.loc[d["date"] <= CUTOFF, "regime_close"].reset_index(drop=True)
    trunc = dtr["regime_close"].reset_index(drop=True)
    s["causality_mismatches"] = int((full != trunc).sum())
    pd.DataFrame([s]).to_csv(OUT / "regime_summary.csv", index=False)

    print(f"rows={len(d)}  {d.date.min().date()} .. {d.date.max().date()}")
    print(f"warmup days: {int(d.warmup.sum())}, first label: {d.loc[~d.warmup, 'date'].iloc[0].date()}")
    print(f"periods={len(periods)}  causality_mismatches={s['causality_mismatches']}")
    print(f"days long/short/flat/rebound = {s['days_long']}/{s['days_short']}/"
          f"{s['days_flat']}/{s['days_rebound']}")
    print(periods.to_string(index=False))


if __name__ == "__main__":
    main()
