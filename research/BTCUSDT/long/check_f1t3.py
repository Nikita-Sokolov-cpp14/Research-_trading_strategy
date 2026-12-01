#!/usr/bin/env python3
"""Apply flat-selected F1 / F1-TP3 to all long regime windows (transfer test).

Variants:
  F1_TP3  - 300s/W360/sigma2.0 momentum pz0i1 c0 TP3%/SL0.75% (flat-selected)
  F1_TP5  - same, TP5%
  L1_long - 60s/W60/sigma2.5 momentum pz1i0 c0 TP5%/SL0.75% (long-selected baseline)

Outputs research/BTCUSDT/long/results/:
  f1t3_on_long_per_window.csv
  f1t3_on_long_aggregate.csv
  f1t3_on_long_yearly.csv
  f1t3_on_long_fee.csv

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/long/check_f1t3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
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
WINDOW_DIR = Path("/tmp/opencode/long_windows")
OUT = HERE / "results"
FEE_BPS = 16.0
GAP = 3600
HOLD = 172800
DAY_MS = 86_400_000

VARIANTS = {
    "F1_TP3": dict(interval_sec=300, window_size=360, sigma=2.0, signal_mode="momentum",
                   pz_weight=0.0, intz_weight=1.0, confirm_intervals=0,
                   take_profit=0.03, stop_loss=0.0075),
    "F1_TP5": dict(interval_sec=300, window_size=360, sigma=2.0, signal_mode="momentum",
                   pz_weight=0.0, intz_weight=1.0, confirm_intervals=0,
                   take_profit=0.05, stop_loss=0.0075),
    "L1_long": dict(interval_sec=60, window_size=60, sigma=2.5, signal_mode="momentum",
                    pz_weight=1.0, intz_weight=0.0, confirm_intervals=0,
                    take_profit=0.05, stop_loss=0.0075),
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
                    pf=0.0, dd=0.0, max_losses=0, tp=0, sl=0, timeout=0)
    pnl = trades.sort_values("entry_ts").pnl_pct.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    reasons = trades.exit_reason.value_counts().to_dict()
    return dict(
        trades=int(len(pnl)),
        net=round(float(pnl.sum()), 2),
        gross=round(float(pnl.sum() + 0.32 * len(pnl)), 2),
        expectancy=round(float(pnl.mean()), 3),
        win_rate=round(float((pnl > 0).mean() * 100), 1),
        pf=round(float(min(pf, 999.0)), 2),
        dd=round(dd, 2),
        max_losses=max_streak(pnl),
        tp=int(reasons.get("tp", 0)),
        sl=int(reasons.get("sl", 0)),
        timeout=int(reasons.get("timeout", 0)),
    )


def window_specs() -> list[dict]:
    specs = []
    for f in sorted(WINDOW_DIR.glob("long_*.csv")):
        _, start, end = f.stem.split("_")
        start_ts = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
        end_ts = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=f.stem, file=f, start=start_ts, end=end_ts,
                          days=(end_ts - start_ts + 1) / DAY_MS))
    return specs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = window_specs()
    rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        for interval, grp in pd.DataFrame(VARIANTS).T.groupby("interval_sec"):
            dint = aggregate_intervals(df1, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(np.float64)
            cache = {}
            for name, c in grp.iterrows():
                w = int(c.window_size)
                if w not in cache:
                    comp = compute_pfd_components(dint, w, "vwap", max_gap_sec=GAP)
                    reg = compute_regime_features(dint, comp, price_source="vwap",
                                                  autocorr_window=0, vol_window=0,
                                                  max_gap_sec=GAP)
                    cache[w] = (comp, reg)
                comp, reg = cache[w]
                skey = (w, float(c.sigma), c.signal_mode, float(c.pz_weight),
                        float(c.intz_weight), int(c.confirm_intervals))
                if skey not in cache:
                    cache[skey] = compute_signals_from_components(
                        dint, comp, float(c.sigma),
                        signal_mode=str(c.signal_mode),
                        confirm_intervals=int(c.confirm_intervals),
                        trend_ema_span=0, trend_filter_mode="aligned", direction="long",
                        pz_weight=float(c.pz_weight), intz_weight=float(c.intz_weight),
                        trend_prices=dint["vwap_last"].to_numpy(np.float64),
                        trend_strength_min=0.0,
                        autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                        autocorr=reg.get("autocorr"),
                        vol_window=0, vol_ratio_min=0.0, vol_ratio_max=1e9,
                        vol_ratio=reg.get("vol_ratio"),
                        vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                        vol24=reg.get("vol24"), vol1h=reg.get("vol1h"),
                        volspike=reg.get("volspike"),
                    )
                res = run_backtest(
                    ts, cache[skey].astype(np.int8), px, arrays,
                    float(c.take_profit), float(c.stop_loss), HOLD,
                    FEE_BPS, True, start_ts=spec["start"], end_ts=spec["end"],
                    max_gap_sec=GAP,
                )
                tr = res.to_frame()
                tr["variant"] = name
                tr["window"] = spec["label"]
                all_trades.append(tr)
                rows.append({"variant": name, "window": spec["label"],
                             "days": round(spec["days"], 1), **metrics(tr)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(rows)
    per_window.to_csv(OUT / "f1t3_on_long_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(OUT / "f1t3_on_long_trades.csv", index=False)

    agg = []
    for name, g in trades.groupby("variant"):
        pos = int((per_window[(per_window.variant == name)]["net"] > 0).sum())
        agg.append({"variant": name, "windows": len(specs),
                    "days": int(sum(s["days"] for s in specs)),
                    "positive_windows": pos, **metrics(g)})
    agg = pd.DataFrame(agg)
    agg.to_csv(OUT / "f1t3_on_long_aggregate.csv", index=False)

    trades["year"] = pd.to_datetime(trades.entry_ts, unit="ms", utc=True).dt.year
    yearly = []
    for (name, y), g in trades.groupby(["variant", "year"]):
        yearly.append({"variant": name, "year": int(y), **metrics(g)})
    pd.DataFrame(yearly).to_csv(OUT / "f1t3_on_long_yearly.csv", index=False)

    fee = []
    for name, g in trades.groupby("variant"):
        for f in (0, 2, 5.5, 16):
            pnl = g.pnl_pct.to_numpy(float) + (0.32 - 0.02 * f)
            fee.append({"variant": name, "fee_bps": f, "trades": len(g),
                        "net": round(float(pnl.sum()), 2)})
    pd.DataFrame(fee).to_csv(OUT / "f1t3_on_long_fee.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print("\n=== all 10 long windows ===")
    print(agg.to_string(index=False))
    print("\n=== yearly ===")
    print(pd.DataFrame(yearly).pivot(index="variant", columns="year", values="net").to_string())
    print("\n=== per window net ===")
    print(per_window.pivot(index="window", columns="variant", values="net").to_string())


if __name__ == "__main__":
    main()
