#!/usr/bin/env python3
"""Shared evaluation for classic indicator signals on OHLC bars."""
from __future__ import annotations

import numpy as np
import pandas as pd


def event_stats(bars: pd.DataFrame, signal: pd.Series, horizons=(1, 3, 6, 12),
                fee_bps: float = 16.0) -> pd.DataFrame:
    close = bars["close"].to_numpy(float)
    sig = signal.to_numpy()
    rows = []
    for h in horizons:
        fwd = np.full(len(close), np.nan)
        if h < len(close):
            fwd[:-h] = close[h:] / close[:-h] - 1.0
        long = (sig == 1) & np.isfinite(fwd)
        short = (sig == -1) & np.isfinite(fwd)
        l = fwd[long]
        s = fwd[short]
        rows.append({
            "horizon_bars": h,
            "long_n": int(long.sum()),
            "short_n": int(short.sum()),
            "long_mean_pct": round(float(l.mean() * 100), 3) if len(l) else np.nan,
            "short_mean_pct": round(float(s.mean() * 100), 3) if len(s) else np.nan,
            "long_hit_pct": round(float((l > 0).mean() * 100), 1) if len(l) else np.nan,
            "short_hit_pct": round(float((s < 0).mean() * 100), 1) if len(s) else np.nan,
            "long_short_hit_pct": round(
                float(((l > 0).sum() + (s < 0).sum()) / max(len(l) + len(s), 1) * 100), 1),
            "spread_pct": round(float((l.mean() - s.mean()) * 100), 3) if len(l) and len(s) else np.nan,
            "fee_round_trip_pct": round(2 * fee_bps / 10000 * 100, 3),
        })
    return pd.DataFrame(rows)


def fixed_horizon_strategy(bars: pd.DataFrame, signal: pd.Series, horizon: int,
                           fee_bps: float = 16.0) -> tuple[dict, pd.DataFrame]:
    """One position at a time, enter at bar close, exit after `horizon` bars."""
    close = bars["close"].to_numpy(float)
    dt = bars["datetime"].to_numpy()
    sig = signal.to_numpy()
    fee = 2 * fee_bps / 10000
    trades = []
    next_free = 0
    for i in range(len(close)):
        if sig[i] == 0 or i < next_free:
            continue
        j = min(i + horizon, len(close) - 1)
        if j <= i:
            continue
        side = int(sig[i])
        pnl = (side * (close[j] / close[i] - 1.0) - fee) * 100
        trades.append({
            "entry_time": dt[i], "exit_time": dt[j], "side": side,
            "entry_price": close[i], "exit_price": close[j],
            "pnl_pct": pnl, "hold_bars": j - i,
        })
        next_free = j + 1
    t = pd.DataFrame(trades)
    if t.empty:
        return {"trades": 0, "net_pnl_pct": 0.0, "expectancy_pct": 0.0,
                "win_rate_pct": 0.0, "profit_factor": 0.0,
                "max_drawdown_pct": 0.0, "avg_hold_bars": 0.0}, t
    pnl = t["pnl_pct"].to_numpy()
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = 999.0 if gl <= 1e-12 and gp > 0 else (gp / gl if gl > 0 else 0.0)
    return {
        "trades": int(len(t)),
        "net_pnl_pct": round(float(pnl.sum()), 2),
        "expectancy_pct": round(float(pnl.mean()), 3),
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 1),
        "profit_factor": round(float(pf), 2),
        "max_drawdown_pct": round(dd, 2),
        "avg_hold_bars": round(float(t["hold_bars"].mean()), 1),
    }, t
