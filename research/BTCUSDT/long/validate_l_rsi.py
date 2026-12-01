#!/usr/bin/env python3
"""Apply RSI(14) entry filters to the best long-regime variants.

Variants (top of the long walk-forward):
  L1  60s / W60  / sigma 2.5 / momentum / pz1 intz0 / confirm 0 / TP5%  SL0.75%
  L2 300s / W180 / sigma 1.5 / reversal / pz1 intz0 / confirm 0 / TP2%  SL0.625%
  L3  60s / W360 / sigma 3.0 / reversal / pz1 intz1 / confirm 1 / TP2%  SL0.625%

Filters (entries only, exits unchanged):
  none
  rsi>50 5m   - long only when 15m/5m RSI(14) of the last completed bar > 50
  rsi>50 15m
  rsi<50 15m  - control (opposite direction)

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/long/validate_l_rsi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/BTCUSDT"))

from market_data import load_5m, resample_bars  # noqa: E402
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
TARGET = "long_20241101_20241212"
FEE_BPS = 16.0
GAP = 3600
HOLD = 172800
DAY_MS = 86_400_000

VARIANTS = {
    "L1": dict(interval_sec=60, window_size=60, sigma=2.5, signal_mode="momentum",
               pz_weight=1.0, intz_weight=0.0, confirm_intervals=0,
               take_profit=0.05, stop_loss=0.0075),
    "L2": dict(interval_sec=300, window_size=180, sigma=1.5, signal_mode="reversal",
               pz_weight=1.0, intz_weight=0.0, confirm_intervals=0,
               take_profit=0.02, stop_loss=0.00625),
    "L3": dict(interval_sec=60, window_size=360, sigma=3.0, signal_mode="reversal",
               pz_weight=1.0, intz_weight=1.0, confirm_intervals=1,
               take_profit=0.02, stop_loss=0.00625),
}


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def rsi_at_entries(bars: pd.DataFrame, entry_ts: np.ndarray, minutes: int) -> np.ndarray:
    close_time = bars["ts"].to_numpy(np.int64) + int(minutes) * 60_000
    values = rsi(bars["close"]).to_numpy(float)
    idx = np.searchsorted(close_time, entry_ts, side="right") - 1
    out = np.full(len(entry_ts), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def max_consecutive_losses(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def metrics(trades: pd.DataFrame, days: float) -> dict:
    if trades.empty:
        return dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                    dd=0.0, max_losses=0, avg_hold_h=0.0)
    pnl = trades.sort_values("entry_ts")["pnl_pct"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    return dict(
        trades=int(len(pnl)),
        net=round(float(pnl.sum()), 2),
        expectancy=round(float(pnl.mean()), 3),
        win_rate=round(float((pnl > 0).mean() * 100), 1),
        pf=round(float(min(pf, 999.0)), 2),
        dd=round(dd, 2),
        max_losses=max_consecutive_losses(pnl),
        avg_hold_h=round(float(trades["hold_sec"].mean()) / 3600, 1),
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
    base5 = load_5m()
    bars15 = resample_bars(base5, "15min")
    specs = window_specs()

    rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        for interval, grp in pd.DataFrame(VARIANTS).T.groupby("interval_sec"):
            dint = aggregate_intervals(df1, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(np.float64)
            comp_cache, signal_cache = {}, {}
            for vid, c in grp.iterrows():
                wkey = int(c.window_size)
                if wkey not in comp_cache:
                    comp = compute_pfd_components(dint, wkey, "vwap", max_gap_sec=GAP)
                    regime = compute_regime_features(
                        dint, comp, price_source="vwap", autocorr_window=0,
                        vol_window=0, max_gap_sec=GAP)
                    comp_cache[wkey] = (comp, regime)
                comp, regime = comp_cache[wkey]
                skey = (wkey, float(c.sigma), c.signal_mode, float(c.pz_weight),
                        float(c.intz_weight), int(c.confirm_intervals))
                if skey not in signal_cache:
                    signal_cache[skey] = compute_signals_from_components(
                        dint, comp, float(c.sigma),
                        signal_mode=str(c.signal_mode),
                        confirm_intervals=int(c.confirm_intervals),
                        trend_ema_span=0, trend_filter_mode="aligned", direction="long",
                        pz_weight=float(c.pz_weight), intz_weight=float(c.intz_weight),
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
                signal = signal_cache[skey]

                rsi5 = rsi_at_entries(base5, ts, 5)
                rsi15 = rsi_at_entries(bars15, ts, 15)
                masks = {
                    "none": np.ones(len(ts), dtype=bool),
                    "rsi>50 5m": np.isfinite(rsi5) & (rsi5 > 50),
                    "rsi>50 15m": np.isfinite(rsi15) & (rsi15 > 50),
                    "rsi<50 15m": np.isfinite(rsi15) & (rsi15 < 50),
                }
                for fname, fmask in masks.items():
                    sg = np.where(fmask, signal, 0).astype(np.int8)
                    res = run_backtest(
                        ts, sg, px, arrays,
                        float(c.take_profit), float(c.stop_loss), HOLD,
                        FEE_BPS, True, start_ts=spec["start"], end_ts=spec["end"],
                        max_gap_sec=GAP,
                    )
                    trades = res.to_frame()
                    trades["variant"] = vid
                    trades["filter"] = fname
                    trades["window"] = spec["label"]
                    all_trades.append(trades)
                    m = metrics(trades, spec["days"])
                    rows.append({"variant": vid, "filter": fname, "window": spec["label"],
                                 "window_days": round(spec["days"], 1), **m})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(rows)
    per_window.to_csv(OUT / "l_rsi_per_window.csv", index=False)
    trades_all = pd.concat(all_trades, ignore_index=True)
    trades_all.to_csv(OUT / "l_rsi_trades.csv", index=False)

    other_days = sum(s["days"] for s in specs if s["label"] != TARGET)
    target_days = next(s["days"] for s in specs if s["label"] == TARGET)
    agg_rows = []
    for (vid, fname), g in trades_all.groupby(["variant", "filter"]):
        pos = int((per_window[(per_window.variant == vid) & (per_window["filter"] == fname) &
                              (per_window.window != TARGET)]["net"] > 0).sum())
        for scope, part, days in (
            ("selection", g[g.window == TARGET], target_days),
            ("other_long", g[g.window != TARGET], other_days),
            ("all_long", g, other_days + target_days),
        ):
            agg_rows.append({"variant": vid, "filter": fname, "scope": scope,
                             **metrics(part, days),
                             "positive_windows": pos if scope == "other_long" else np.nan})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(OUT / "l_rsi_aggregate.csv", index=False)

    fee_rows = []
    for (vid, fname), g in trades_all.groupby(["variant", "filter"]):
        part = g[g.window != TARGET]
        for fee in (0, 2, 5.5, 16):
            pnl = part.pnl_pct.to_numpy(float) + (0.32 - 0.02 * fee)
            fee_rows.append({"variant": vid, "filter": fname, "fee_bps": fee,
                             "trades": len(part), "net": round(float(pnl.sum()), 2)})
    pd.DataFrame(fee_rows).to_csv(OUT / "l_rsi_fee.csv", index=False)

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print("\n=== other long windows ===")
    print(agg[agg.scope == "other_long"].to_string(index=False))
    print("\n=== per window net (15m filters) ===")
    print(per_window.pivot_table(index="window", columns=["variant", "filter"],
                                 values="net").to_string())


if __name__ == "__main__":
    main()
