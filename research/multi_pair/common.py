#!/usr/bin/env python3
"""Shared helpers for the multi-pair 60s screening study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_DIR = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/research/out")
PAIRS = sorted(p.stem.replace("_60s", "") for p in SOURCE_DIR.glob("*_60s.parquet"))
HERE = Path(__file__).resolve().parent
TMP = Path("/tmp/opencode/multi_pair")
DAY_MS = 86_400_000
BASE_COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]


def load_pair(pair: str) -> pd.DataFrame:
    p = SOURCE_DIR / f"{pair}_60s.parquet"
    df = pd.read_parquet(p)
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    # the 60s parquet has no open/vwap; close is the best available proxy
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["vwap"] = df["close"]
    df["rows"] = df.get("rows", 0)
    return df


def daily_bars(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["day"] = (d.ts.to_numpy(np.int64) // DAY_MS) * DAY_MS
    g = d.groupby("day", sort=True)
    out = pd.DataFrame({
        "date": pd.to_datetime(g.day.first().index, unit="ms", utc=True).tz_convert(None),
        "open": g.open.first().to_numpy(),
        "high": g.high.max().to_numpy(),
        "low": g.low.min().to_numpy(),
        "close": g.close.last().to_numpy(),
        "buy_vol": g.buy_vol.sum().to_numpy(),
        "sell_vol": g.sell_vol.sum().to_numpy(),
        "trade_count": g.trade_count.sum().to_numpy(),
        "vol": (g.buy_vol.sum() + g.sell_vol.sum()).to_numpy(),
    })
    return out.reset_index(drop=True)


def window(df: pd.DataFrame, start_day: str | pd.Timestamp, end_day: str | pd.Timestamp,
           warm_days: int = 4, tail_days: int = 2) -> pd.DataFrame:
    start = pd.Timestamp(start_day).normalize()
    end = pd.Timestamp(end_day).normalize()
    start_ms = int(start.value // 1_000_000)
    end_ms = int((end + pd.Timedelta(days=1)).value // 1_000_000) - 1
    lo = start_ms - warm_days * DAY_MS
    hi = end_ms + tail_days * DAY_MS
    return df[(df.ts >= lo) & (df.ts <= hi)].reset_index(drop=True)


def bounds(start_day: str | pd.Timestamp, end_day: str | pd.Timestamp) -> tuple[int, int]:
    start = pd.Timestamp(start_day).normalize()
    end = pd.Timestamp(end_day).normalize()
    return (int(start.value // 1_000_000),
            int((end + pd.Timedelta(days=1)).value // 1_000_000) - 1)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df[BASE_COLS].copy()
    out.to_csv(path, sep="\t", index=False)


def metrics(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                    dd=0.0, max_losses=0, avg_hold_h=0.0)
    pnl = trades.sort_values("entry_ts").pnl_pct.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return dict(trades=int(len(pnl)), net=round(float(pnl.sum()), 2),
                expectancy=round(float(pnl.mean()), 3),
                win_rate=round(float((pnl > 0).mean() * 100), 1),
                pf=round(float(min(pf, 999.0)), 2), dd=round(dd, 2),
                max_losses=best,
                avg_hold_h=round(float(trades["hold_sec"].mean()) / 3600, 1))


PARAM_GRID = {
    "interval_sec": [60, 300],
    "window_size": [60, 180, 360],
    "sigma": [1.5, 2.0, 2.5, 3.0],
    "price_source": ["vwap"],
    "signal_mode": ["momentum", "reversal"],
    "direction": ["long", "short"],
    "pz_weight": [1.0, 1.0, 0.0],
    "intz_weight": [1.0, 0.0, 1.0],
    "confirm_intervals": [0, 1],
    "trend_ema_span": [0],
    "trend_filter_mode": ["aligned"],
    "trend_strength_min": [0.0],
    "autocorr_window": [0],
    "autocorr_mode": ["follow"],
    "autocorr_threshold": [0.0],
    "vol_window": [0],
    "vol_ratio_min": [0.0],
    "vol_ratio_max": [1000000000.0],
    "vol24_max": [0.0],
    "vol1h_max": [0.0],
    "volspike_max": [0.0],
    "take_profit": [0.015, 0.03, 0.05],
    "stop_loss": [0.005, 0.0075],
    "max_hold_sec": [172800],
}


def wf_settings(days: int) -> dict | None:
    """Pick a walk-forward layout that fits the window length."""
    days = int(days)
    if days >= 60:
        return dict(n_folds=3, train=30, test=10)
    if days >= 45:
        return dict(n_folds=3, train=20, test=8)
    if days >= 30:
        return dict(n_folds=2, train=15, test=7)
    if days >= 20:
        return dict(n_folds=2, train=10, test=5)
    if days >= 14:
        return dict(n_folds=1, train=8, test=5)
    return None


def write_config(path: Path, wf: dict) -> None:
    lines = ["params:"]
    for k, v in PARAM_GRID.items():
        vals = ", ".join(str(x) for x in v)
        lines.append(f"  {k}: [{vals}]")
    lines += [
        "", "walk_forward:",
        f"  n_folds: {wf['n_folds']}",
        "  walk_forward_mode: rolling",
        f"  train_days: {wf['train']}",
        f"  test_days: {wf['test']}",
        "  objective: expectancy",
        "  min_trades: 3",
        "  min_profit_factor: 0.0",
        "  min_total_trades: 0",
        "  max_gap_sec: 3600",
        "", "backtest:",
        "  fee_bps: 16",
        "  conservative_intrabar: true",
        "",
    ]
    path.write_text("\n".join(lines))
