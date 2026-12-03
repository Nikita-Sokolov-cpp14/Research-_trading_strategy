#!/usr/bin/env python3
"""Generate full-history trades for the BTC and ETH working configs.

Reads monthly parquet slices produced by build_slices.py, runs the same PFD
pipeline as walk_forward.optimize per calendar month (5-day warm-up,
3-day tail for exits) and writes one trades CSV per symbol.

Configs:
  BTC S1_rsi15   : 300s/W60/s2 momentum short p1i1 c1 TP3/SL0.75 + RSI<50 15m
  BTC F1t3        : 300s/W360/s2 momentum long p0i1 c0 TP3/SL0.75
  ETH V5_2026     : 60s/W180/s3 reversal short p0i1 c1 TP5/SL0.5 + RSI<50 15m

Usage:
    PYTHONPATH=. python3 research/correlation/generate_trades.py btc
    PYTHONPATH=. python3 research/correlation/generate_trades.py eth
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals,
    compute_pfd_components,
    compute_regime_features,
    compute_signals_from_components,
)

SLICES = Path("/tmp/opencode/corr")
OUT = Path("/tmp/opencode/corr")
FEE_BPS = 16.0
GAP = 3600
DAY_MS = 86_400_000
WARMUP_DAYS = 5
TAIL_DAYS = 3

CONFIGS = {
    "btc": [
        dict(name="S1_rsi15", direction="short", interval=300, window=60, sigma=2.0,
             mode="momentum", pz=1.0, intz=1.0, confirm=1, tp=0.03, sl=0.0075,
             rsi="<"),
        dict(name="F1t3", direction="long", interval=300, window=360, sigma=2.0,
             mode="momentum", pz=0.0, intz=1.0, confirm=0, tp=0.03, sl=0.0075,
             rsi=None),
    ],
    "eth": [
        dict(name="V5_2026_rsi50_15m", direction="short", interval=60, window=180, sigma=3.0,
             mode="reversal", pz=0.0, intz=1.0, confirm=1, tp=0.05, sl=0.005,
             rsi="<"),
    ],
}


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


def bars_from_1s(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    step = minutes * 60_000
    bucket = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": bucket, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    return pd.DataFrame({"ts": g.ts.first().index, "close": g.close.last().to_numpy()})


def rsi_at_entries(bars: pd.DataFrame, entry_ts: np.ndarray, minutes: int) -> np.ndarray:
    close_time = bars["ts"].to_numpy(np.int64) + int(minutes) * 60_000
    values = rsi_wilder(bars["close"]).to_numpy(float)
    idx = np.searchsorted(close_time, entry_ts, side="right") - 1
    out = np.full(len(entry_ts), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def month_bounds(month: str) -> tuple[int, int]:
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    return int(start.value // 1_000_000), int(end.value // 1_000_000) - 1


def load_window(sym_dir: Path, month: str) -> pd.DataFrame:
    start_ms, end_ms = month_bounds(month)
    lo = start_ms - WARMUP_DAYS * DAY_MS
    hi = end_ms + TAIL_DAYS * DAY_MS
    parts = []
    for f in sorted(sym_dir.glob("*.parquet")):
        df = pd.read_parquet(f)
        if len(df) == 0:
            continue
        if df.ts.iloc[-1] < lo or df.ts.iloc[0] > hi:
            continue
        parts.append(df[(df.ts >= lo) & (df.ts <= hi)])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    symbol = sys.argv[1]
    sym_dir = SLICES / symbol
    configs = CONFIGS[symbol]
    months = sorted(f.stem for f in sym_dir.glob("*.parquet"))
    rows = []
    for month in months:
        df = load_window(sym_dir, month)
        if df.empty:
            continue
        start_ms, end_ms = month_bounds(month)
        arrays = df_to_arrays(df)
        bars15 = bars_from_1s(df, 15)
        for interval, grp in pd.DataFrame(configs).groupby("interval"):
            dint = aggregate_intervals(df, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(np.float64)
            comp_cache, regime_cache, sig_cache = {}, {}, {}
            for c in grp.to_dict("records"):
                wkey = (int(c["window"]), "vwap")
                if wkey not in comp_cache:
                    comp_cache[wkey] = compute_pfd_components(
                        dint, int(c["window"]), "vwap", max_gap_sec=GAP)
                    regime_cache[wkey] = compute_regime_features(
                        dint, comp_cache[wkey], price_source="vwap",
                        autocorr_window=0, vol_window=0, max_gap_sec=GAP)
                comp = comp_cache[wkey]
                regime = regime_cache[wkey]
                skey = (int(c["window"]), float(c["sigma"]), c["mode"],
                        float(c["pz"]), float(c["intz"]), int(c["confirm"]),
                        c["direction"])
                if skey not in sig_cache:
                    sig_cache[skey] = compute_signals_from_components(
                        dint, comp, float(c["sigma"]),
                        signal_mode=c["mode"], confirm_intervals=int(c["confirm"]),
                        trend_ema_span=0, trend_filter_mode="aligned",
                        direction=c["direction"],
                        pz_weight=float(c["pz"]), intz_weight=float(c["intz"]),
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
                signal = sig_cache[skey]
                if c["rsi"]:
                    rsi15 = rsi_at_entries(bars15, ts, 15)
                    mask = np.isfinite(rsi15) & (rsi15 < 50) if c["rsi"] == "<" \
                        else np.isfinite(rsi15) & (rsi15 > 50)
                    signal = np.where(mask, signal, 0)
                res = run_backtest(
                    ts, signal.astype(np.int8), px, arrays,
                    float(c["tp"]), float(c["sl"]), 172800,
                    FEE_BPS, True, start_ts=start_ms, end_ts=end_ms + TAIL_DAYS * DAY_MS,
                    max_gap_sec=GAP,
                )
                t = res.to_frame()
                if t.empty:
                    continue
                # keep only entries that belong to this month; the extra tail is
                # used solely to let trades opened near month-end exit normally.
                t = t[t.entry_ts <= end_ms].copy()
                if t.empty:
                    continue
                t["config"] = c["name"]
                t["symbol"] = symbol
                rows.append(t)
        print(f"{symbol} {month}: rows={len(df):,}", flush=True)
    trades = pd.concat(rows, ignore_index=True)
    # keep entries inside the month (each month is processed exactly once)
    trades["month"] = pd.to_datetime(trades.entry_ts, unit="ms", utc=True).dt.strftime("%Y-%m")
    trades.to_csv(OUT / f"{symbol}_trades.csv", index=False)
    print(f"saved {OUT / (symbol + '_trades.csv')}: {len(trades)} trades")
    print(trades.groupby("config").pnl_pct.agg(["count", "sum"]).round(2))


if __name__ == "__main__":
    main()
