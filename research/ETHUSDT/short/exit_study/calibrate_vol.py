#!/usr/bin/env python3
"""Calibrate volatility estimators for the adaptive SL variants.

Prints the distribution of three stop-size estimators at real entry signals:
  * sig_px          (PFD interval volatility)
  * ATR(14) on 5m   (classic ATR, % of price)
  * ATR(900) on 1s  (15-minute ATR, % of price)
  * EWMA vol on 1s  (ewm span=3600 of squared 1s returns, scaled to 1h)

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/calibrate_vol.py short_20260518_20260615
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/calibrate_vol.py short_20260219_20260324
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.data_loader import load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

WINDOW_DIR = Path("/tmp/opencode/eth_windows")
GAP = 3600


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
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


def atr_bars(df: pd.DataFrame, minutes: int, period: int) -> tuple[np.ndarray, np.ndarray]:
    step = minutes * 60_000
    if minutes == 1:
        ts = df.ts.to_numpy(np.int64)
        high = df.high.to_numpy(float)
        low = df.low.to_numpy(float)
        close = df.close.to_numpy(float)
    else:
        bucket = (df.ts.to_numpy(np.int64) // step) * step
        g = pd.DataFrame({"ts": bucket, "high": df.high.to_numpy(float),
                          "low": df.low.to_numpy(float), "close": df.close.to_numpy(float)})
        g = g.groupby("ts", sort=True).agg(high=("high", "max"), low=("low", "min"),
                                           close=("close", "last"))
        ts = g.index.to_numpy(np.int64)
        high = g.high.to_numpy(float)
        low = g.low.to_numpy(float)
        close = g.close.to_numpy(float)
    prev_close = np.r_[np.nan, close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close),
                                           np.abs(low - prev_close)))
    tr = np.where(np.isfinite(tr), tr, high - low)
    atr = pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy()
    return ts + step, atr / close


def ewma_vol_1s(df: pd.DataFrame, span: int = 3600) -> tuple[np.ndarray, np.ndarray]:
    ts = df.ts.to_numpy(np.int64)
    close = df.close.to_numpy(float)
    ret = pd.Series(close).pct_change().fillna(0.0)
    var = (ret * ret).ewm(span=span, adjust=False).mean()
    return ts, np.sqrt(var.to_numpy()) * np.sqrt(span)


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "short_20260518_20260615"
    df = load_aggregated_1s(str(WINDOW_DIR / f"{label}.csv"))
    dint = aggregate_intervals(df, 60)
    comp = compute_pfd_components(dint, 180, "vwap", max_gap_sec=GAP)
    regime = compute_regime_features(dint, comp, price_source="vwap",
                                     autocorr_window=0, vol_window=0, max_gap_sec=GAP)
    common = dict(signal_mode="reversal", confirm_intervals=1, trend_ema_span=0,
                  trend_filter_mode="aligned", trend_strength_min=0.0,
                  pz_weight=0.0, intz_weight=1.0,
                  trend_prices=dint["vwap_last"].to_numpy(float),
                  autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                  autocorr=regime.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                  vol_ratio_max=1e9, vol_ratio=regime.get("vol_ratio"),
                  vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                  vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
                  volspike=regime.get("volspike"))
    sig = compute_signals_from_components(dint, comp, 3.0, direction="short", **common)
    sig_ts = dint["close_last_ts"].to_numpy(np.int64)

    # RSI 15m entry filter
    step = 15 * 60_000
    bucket = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": bucket, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    b_ts = g.ts.first().index.to_numpy(np.int64)
    b_close = g.close.last().to_numpy(float)
    close_t = b_ts + step
    idx = np.searchsorted(close_t, sig_ts, side="right") - 1
    rsi = np.full(len(sig_ts), np.nan)
    ok = idx >= 0
    rsi[ok] = rsi_wilder(pd.Series(b_close)).to_numpy(float)[idx[ok]]
    entry = (sig == -1) & np.isfinite(rsi) & (rsi < 50)

    est = {}
    sp = comp["sig_px"]
    est["sig_px"] = (np.interp(sig_ts, dint["close_last_ts"].to_numpy(np.int64), sp), sig_ts)

    ts5, atr5 = atr_bars(df, 5, 14)
    est["atr5m"] = (atr5, ts5)
    ts1, atr1 = atr_bars(df, 1, 900)
    est["atr1s"] = (atr1, ts1)
    tse, ewm = ewma_vol_1s(df)
    est["ewma1s"] = (ewm, tse)

    print(f"window {label}: entries={int(entry.sum())}")
    rows = []
    for name, (vals, times) in est.items():
        j = np.searchsorted(times, sig_ts[entry], side="right") - 1
        v = vals[j]
        v = v[np.isfinite(v)]
        rows.append({"estimator": name, "n": len(v),
                     "p10": np.percentile(v, 10), "p50": np.median(v),
                     "p90": np.percentile(v, 90)})
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
