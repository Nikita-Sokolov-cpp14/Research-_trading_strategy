#!/usr/bin/env python3
"""Check whether F1/F2 parameter sets work in both directions on flat OOS.

Evaluates four combinations on the 14 flat windows (selection window excluded):
  F1 params x long   (baseline)
  F1 params x short
  F2 params x long
  F2 params x short  (baseline)

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/flat/check_direction_params.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT))

from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals,
    compute_pfd_components,
    compute_regime_features,
    compute_signals_from_components,
)

HERE = Path(__file__).resolve().parent
WINDOW_DIR = Path("/tmp/opencode/regime_windows")
OUT = HERE / "results"
TARGET = "flat_20250802_20250920"
FEE_BPS = 16.0
GAP = 3600
HOLD = 172800
DAY_MS = 86_400_000

F1 = dict(interval_sec=300, window_size=360, sigma=2.0, signal_mode="momentum",
          pz_weight=0.0, intz_weight=1.0, confirm_intervals=0,
          take_profit=0.05, stop_loss=0.0075)
F2 = dict(interval_sec=300, window_size=180, sigma=2.0, signal_mode="momentum",
          pz_weight=1.0, intz_weight=1.0, confirm_intervals=1,
          take_profit=0.05, stop_loss=0.00625)

COMBOS = {
    "F1_long": (F1, "long"),
    "F1_short": (F1, "short"),
    "F2_long": (F2, "long"),
    "F2_short": (F2, "short"),
}


def max_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return dict(trades=0, net=0.0, gross=0.0, expectancy=0.0, win_rate=0.0,
                    pf=0.0, dd=0.0, max_losses=0)
    pnl = trades.sort_values("entry_ts").pnl_pct.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return dict(
        trades=int(len(pnl)),
        net=round(float(pnl.sum()), 2),
        gross=round(float(pnl.sum() + 0.32 * len(pnl)), 2),
        expectancy=round(float(pnl.mean()), 3),
        win_rate=round(float((pnl > 0).mean() * 100), 1),
        pf=round(float(min(pf, 999.0)), 2),
        dd=round(dd, 2),
        max_losses=max_streak(pnl),
    )


def window_specs() -> list[dict]:
    periods = pd.read_csv(ROOT / "research/BTCUSDT/out/regime_lsfb/regime_periods_ema_20_100_c3.csv",
                          parse_dates=["start", "end"])
    periods = periods[periods.regime == "flat"].sort_values("start").reset_index(drop=True)
    specs = []
    for row in periods.itertuples():
        start_day = pd.Timestamp(row.start).normalize()
        end_day = pd.Timestamp(row.end).normalize()
        label = f"flat_{start_day:%Y%m%d}_{end_day:%Y%m%d}"
        start_ts = int(start_day.value // 1_000_000)
        end_ts = int((end_day + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=label, file=WINDOW_DIR / f"{label}.csv",
                          start=start_ts, end=end_ts))
    return specs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = window_specs()
    rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        dint = aggregate_intervals(df1, 300)
        ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(np.float64)
        comp_cache, sig_cache = {}, {}
        for name, (p, direction) in COMBOS.items():
            w = int(p["window_size"])
            if w not in comp_cache:
                comp = compute_pfd_components(dint, w, "vwap", max_gap_sec=GAP)
                regime = compute_regime_features(dint, comp, price_source="vwap",
                                                 autocorr_window=0, vol_window=0,
                                                 max_gap_sec=GAP)
                comp_cache[w] = (comp, regime)
            comp, regime = comp_cache[w]
            skey = (w, p["sigma"], p["signal_mode"], p["pz_weight"],
                    p["intz_weight"], p["confirm_intervals"], direction)
            if skey not in sig_cache:
                sig_cache[skey] = compute_signals_from_components(
                    dint, comp, float(p["sigma"]),
                    signal_mode=str(p["signal_mode"]),
                    confirm_intervals=int(p["confirm_intervals"]),
                    trend_ema_span=0, trend_filter_mode="aligned", direction=direction,
                    pz_weight=float(p["pz_weight"]), intz_weight=float(p["intz_weight"]),
                    trend_prices=dint["vwap_last"].to_numpy(np.float64),
                    trend_strength_min=0.0,
                    autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                    autocorr=regime.get("autocorr"),
                    vol_window=0, vol_ratio_min=0.0, vol_ratio_max=1e9,
                    vol_ratio=regime.get("vol_ratio"),
                    vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                    vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
                    volspike=regime.get("volspike"),
                )
            res = run_backtest(
                ts, sig_cache[skey].astype(np.int8), px, arrays,
                float(p["take_profit"]), float(p["stop_loss"]), HOLD,
                FEE_BPS, True, start_ts=spec["start"], end_ts=spec["end"], max_gap_sec=GAP,
            )
            tr = res.to_frame()
            tr["combo"] = name
            tr["window"] = spec["label"]
            all_trades.append(tr)
            rows.append({"combo": name, "window": spec["label"], **metrics(tr)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(rows)
    trades = pd.concat(all_trades, ignore_index=True)
    agg = []
    for name, g in trades.groupby("combo"):
        other = g[g.window != TARGET]
        pos = int((per_window[(per_window.combo == name) &
                              (per_window.window != TARGET)]["net"] > 0).sum())
        agg.append({"combo": name, "positive_windows": pos,
                    "windows": int((per_window.combo == name).sum()) - 1,
                    **metrics(other)})
    agg = pd.DataFrame(agg)
    agg.to_csv(OUT / "direction_params_flat.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n=== OOS (14 flat windows, target excluded) ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
