#!/usr/bin/env python3
"""Causal daily regime labeling for BTCUSDT.

All features at day t use data up to and including day t.
`regime_close` is the state at the close of day t.
`regime` is shifted by one day and is therefore known before day t starts
(no lookahead).

Variants:
  - ema_20_50_200_c2 : responsive EMA trend + rebound
  - ema_50_200_c3    : slower global trend + rebound
  - donchian_50_c2   : 50-day breakout + ATR rebound
  - er_20_c2         : efficiency-ratio trend + rebound
  - kmeans_4_c2      : adaptive trailing-window k-means (learns from past only)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

WARMUP_DAYS = 60
COLORS = {"long": "#2e7d32", "short": "#c62828", "flat": "#9e9e9e", "rebound": "#f9a825"}
REGIMES = ["long", "short", "flat", "rebound"]


def load_daily(path: str = "research/BTCUSDT/out/regime/daily_ohlc.csv") -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["date"])
    d = d.sort_values("date").reset_index(drop=True)
    return d


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    x = d.copy()
    c = x["close"]
    x["ret1"] = c.pct_change()
    x["logret"] = np.log(c).diff()
    for span in (20, 50, 100, 200):
        x[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()
    x["ema20_slope"] = (x["ema20"] - x["ema20"].shift(5)) / c
    x["ema50_slope"] = (x["ema50"] - x["ema50"].shift(10)) / c
    x["ema100_slope"] = (x["ema100"] - x["ema100"].shift(10)) / c
    x["ema200_slope"] = (x["ema200"] - x["ema200"].shift(20)) / c
    x["dist20"] = c / x["ema20"] - 1.0
    x["dist50"] = c / x["ema50"] - 1.0
    x["dist200"] = c / x["ema200"] - 1.0
    x["ret5"] = c.pct_change(5)
    x["ret20"] = c.pct_change(20)
    x["ret60"] = c.pct_change(60)
    x["vol20"] = x["ret1"].rolling(20, min_periods=5).std()
    x["vol60"] = x["ret1"].rolling(60, min_periods=10).std()
    tr = (x["high"] - x["low"]).astype(float)
    x["atr14"] = tr.rolling(14, min_periods=5).mean() / c
    x["hh20"] = x["high"].rolling(20, min_periods=5).max()
    x["ll20"] = x["low"].rolling(20, min_periods=5).min()
    x["hh50"] = x["high"].rolling(50, min_periods=10).max()
    x["ll50"] = x["low"].rolling(50, min_periods=10).min()
    x["dd20"] = c / x["hh20"] - 1.0
    x["reb20"] = c / x["ll20"] - 1.0
    x["reb20_atr"] = x["reb20"] / x["atr14"].replace(0, np.nan)
    x["ret20_atr"] = x["ret20"] / (x["atr14"] * np.sqrt(20)).replace(0, np.nan)
    move = c.diff().abs().rolling(20, min_periods=5).sum()
    x["er20"] = ((c - c.shift(20)) / move.replace(0, np.nan)).clip(-1, 1)
    x["flow"] = (x["buy_vol"] - x["sell_vol"]) / (x["buy_vol"] + x["sell_vol"]).replace(0, np.nan)
    x["flow20"] = x["flow"].rolling(20, min_periods=5).mean()
    x["vol_z"] = (x["vol"] - x["vol"].rolling(20, min_periods=5).mean()) / x["vol"].rolling(
        20, min_periods=5
    ).std().replace(0, np.nan)
    x["range_pct"] = (x["high"] - x["low"]) / c
    x["warmup"] = np.arange(len(x)) < WARMUP_DAYS
    return x


def _state_machine(
    long_cond: np.ndarray,
    short_cond: np.ndarray,
    rebound_cond: np.ndarray,
    confirm: int = 2,
    min_dwell: int = 0,
    confirm_entry: int | None = None,
    confirm_exit: int | None = None,
) -> np.ndarray:
    """Hysteretic state machine. Rebound can only follow a short regime."""
    n = len(long_cond)
    states = np.empty(n, dtype=object)
    cur = "flat"
    pending = None
    count = 0
    days_in_state = 0
    for i in range(n):
        days_in_state += 1
        if cur != "flat" and days_in_state <= min_dwell:
            states[i] = cur
            pending = None
            count = 0
            continue
        if cur == "short":
            if long_cond[i]:
                target = "long"
            elif rebound_cond[i]:
                target = "rebound"
            elif short_cond[i]:
                target = "short"
            else:
                target = "short"
        elif cur == "rebound":
            if short_cond[i]:
                target = "short"
            elif long_cond[i]:
                target = "long"
            elif rebound_cond[i]:
                target = "rebound"
            else:
                target = "flat"
        elif cur == "long":
            if short_cond[i]:
                target = "short"
            elif long_cond[i]:
                target = "long"
            else:
                target = "flat"
        else:
            if long_cond[i]:
                target = "long"
            elif short_cond[i]:
                target = "short"
            else:
                target = "flat"

        if target == cur:
            pending = None
            count = 0
        else:
            if target == pending:
                count += 1
            else:
                pending = target
                count = 1
            need = confirm
            if cur == "flat" and target != "flat" and confirm_entry is not None:
                need = confirm_entry
            elif confirm_exit is not None:
                need = confirm_exit
            if count >= need:
                cur = target
                pending = None
                count = 0
                days_in_state = 1
        states[i] = cur
    return states


def classify_ema(d: pd.DataFrame, fast: int = 20, slow: int = 50, confirm: int = 2,
                 ret_thr: float = 0.03, rebound_atr: float = 1.5,
                 use_fast_rebound: bool = True, min_dwell: int = 0,
                 confirm_entry: int | None = None,
                 confirm_exit: int | None = None) -> pd.Series:
    c = d["close"]
    ef, es = d[f"ema{fast}"], d[f"ema{slow}"]
    slope = d[f"ema{slow}_slope"]
    long_cond = (c > es) & (ef > es) & (slope > 0) & (d["ret20"] > ret_thr)
    short_cond = (c < es) & (ef < es) & (slope < 0) & (d["ret20"] < -ret_thr)
    rebound_cond = d["reb20_atr"] > rebound_atr
    if use_fast_rebound:
        rebound_cond = rebound_cond | (c > ef)
    states = _state_machine(long_cond.fillna(False).to_numpy(),
                            short_cond.fillna(False).to_numpy(),
                            rebound_cond.fillna(False).to_numpy(), confirm, min_dwell,
                            confirm_entry, confirm_exit)
    return pd.Series(states, index=d.index, name="regime_close")


def classify_donchian(d: pd.DataFrame, window: int = 50, confirm: int = 2,
                      rebound_atr: float = 2.0, min_dwell: int = 0) -> pd.Series:
    c = d["close"]
    hh = d["high"].rolling(window, min_periods=10).max().shift(1)
    ll = d["low"].rolling(window, min_periods=10).min().shift(1)
    long_cond = c > hh
    short_cond = c < ll
    rebound_cond = (d["reb20_atr"] > rebound_atr) | (c > d["ema20"])
    states = _state_machine(long_cond.fillna(False).to_numpy(),
                            short_cond.fillna(False).to_numpy(),
                            rebound_cond.fillna(False).to_numpy(), confirm, min_dwell)
    return pd.Series(states, index=d.index, name="regime_close")


def classify_er(d: pd.DataFrame, er_thr: float = 0.30, ret_thr: float = 0.02,
                confirm: int = 2, rebound_atr: float = 1.5, min_dwell: int = 0) -> pd.Series:
    c = d["close"]
    long_cond = (d["er20"] > er_thr) & (d["ret20"] > ret_thr)
    short_cond = (d["er20"] < -er_thr) & (d["ret20"] < -ret_thr)
    rebound_cond = (d["reb20_atr"] > rebound_atr) | (c > d["ema20"])
    states = _state_machine(long_cond.fillna(False).to_numpy(),
                            short_cond.fillna(False).to_numpy(),
                            rebound_cond.fillna(False).to_numpy(), confirm, min_dwell)
    return pd.Series(states, index=d.index, name="regime_close")


def _kmeans(x: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> np.ndarray:
    """Simple deterministic k-means centroids."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=k, replace=False)
    cent = x[idx].copy()
    for _ in range(iters):
        dist = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(axis=2)
        lab = dist.argmin(axis=1)
        for j in range(k):
            m = lab == j
            if m.any():
                cent[j] = x[m].mean(axis=0)
    return cent


def classify_kmeans(d: pd.DataFrame, k: int = 4, window: int = 252,
                     min_history: int = 60, confirm: int = 2, min_dwell: int = 0) -> pd.Series:
    feats = ["ret20", "vol20", "dist50", "ema50_slope", "reb20_atr", "flow20"]
    X = d[feats].copy()
    # Fill early NaNs with cross-sectional medians (past-only after warmup).
    X = X.fillna(X.expanding(min_periods=1).median())
    raw = np.array(["flat"] * len(d), dtype=object)
    for i in range(min_history, len(d)):
        lo = max(0, i - window)
        hist = X.iloc[lo:i].to_numpy(dtype=float)
        if len(hist) < min_history:
            continue
        mu = np.nanmean(hist, axis=0)
        sd = np.nanstd(hist, axis=0)
        sd[sd < 1e-12] = 1.0
        hs = (hist - mu) / sd
        cent = _kmeans(hs, k)
        cur = (X.iloc[i].to_numpy(dtype=float) - mu) / sd
        lab = int(((cent - cur) ** 2).sum(axis=1).argmin())
        # Map clusters by standardized ret20 (feature 0).
        order = np.argsort(cent[:, 0])
        short_i, long_i = order[0], order[-1]
        if lab == long_i:
            raw[i] = "long"
        elif lab == short_i:
            raw[i] = "short"
        else:
            # Middle clusters: positive short-term return but still below EMA50 -> rebound.
            if cent[lab, 0] > 0 and cent[lab, 2] < 0:
                raw[i] = "rebound"
            else:
                raw[i] = "flat"
    # EMA sanity filter: a k-means cluster cannot call a rally "short" while
    # price is above EMA50, nor a crash "long" while price is below EMA50.
    c = d["close"].to_numpy()
    ema20 = d["ema20"].to_numpy()
    ema50 = d["ema50"].to_numpy()
    reb_atr = np.nan_to_num(d["reb20_atr"].to_numpy(), nan=0.0)
    long_cond = (raw == "long") & (c > ema50)
    short_cond = (raw == "short") & (c < ema50)
    rebound_cond = (raw == "rebound") | (c > ema50) | ((reb_atr > 2.0) & (c > ema20))
    states = _state_machine(long_cond, short_cond, rebound_cond, confirm, min_dwell)
    return pd.Series(states, index=d.index, name="regime_close")


VARIANT_BUILDERS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "ema_20_50_200_c2": lambda d: classify_ema(d, fast=20, slow=50, confirm=2,
                                               ret_thr=0.03, rebound_atr=1.5,
                                               use_fast_rebound=True, min_dwell=0),
    "ema_20_100_c3": lambda d: classify_ema(d, fast=20, slow=100, confirm=3,
                                            ret_thr=0.04, rebound_atr=2.0,
                                            use_fast_rebound=True, min_dwell=5),
    "ema_20_200_c3": lambda d: classify_ema(d, fast=20, slow=200, confirm=3,
                                            ret_thr=0.05, rebound_atr=2.0,
                                            use_fast_rebound=True, min_dwell=5),
    "donchian_20_c2": lambda d: classify_donchian(d, window=20, confirm=2,
                                                  rebound_atr=2.0, min_dwell=5),
    "er_20_c2": lambda d: classify_er(d, er_thr=0.30, ret_thr=0.02, confirm=2,
                                      rebound_atr=1.5, min_dwell=0),
    "kmeans_4_c2": lambda d: classify_kmeans(d, k=4, window=252, min_history=60,
                                             confirm=2, min_dwell=0),
    "kmeans_4_c3": lambda d: classify_kmeans(d, k=4, window=252, min_history=60,
                                             confirm=3, min_dwell=5),
}


def add_regimes(d: pd.DataFrame, name: str) -> pd.DataFrame:
    x = d.copy()
    x["regime_close"] = VARIANT_BUILDERS[name](x)
    x.loc[x["warmup"], "regime_close"] = "flat"
    x["regime"] = x["regime_close"].shift(1).fillna("flat")
    x.loc[x["warmup"], "regime"] = "flat"
    return x


def build_periods(d: pd.DataFrame, variant: str) -> pd.DataFrame:
    x = d[~d["warmup"]].copy().reset_index(drop=True)
    if x.empty:
        return pd.DataFrame()
    rows = []
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or x.loc[i, "regime"] != x.loc[start, "regime"]:
            part = x.iloc[start:i]
            p0, p1 = part["close"].iloc[0], part["close"].iloc[-1]
            eq = part["close"] / p0
            peak = eq.cummax()
            dd = (eq / peak - 1).min() * 100
            runup = (eq / eq.cummin() - 1).max() * 100
            rows.append({
                "variant": variant,
                "regime": x.loc[start, "regime"],
                "start": part["date"].iloc[0].date(),
                "end": part["date"].iloc[-1].date(),
                "duration_days": len(part),
                "price_start": round(float(p0), 2),
                "price_end": round(float(p1), 2),
                "return_pct": round((p1 / p0 - 1) * 100, 2),
                "max_drawdown_pct": round(float(dd), 2),
                "max_runup_pct": round(float(runup), 2),
            })
            start = i
    return pd.DataFrame(rows)


def summary(d: pd.DataFrame, periods: pd.DataFrame, variant: str) -> dict:
    x = d[~d["warmup"]]
    years = max((x["date"].iloc[-1] - x["date"].iloc[0]).days / 365.25, 1e-9)
    counts = x["regime"].value_counts()
    out = {
        "variant": variant,
        "days": len(x),
        "years": round(years, 2),
        "periods": len(periods),
        "avg_duration_days": round(periods["duration_days"].mean(), 1) if len(periods) else np.nan,
        "median_duration_days": round(periods["duration_days"].median(), 1) if len(periods) else np.nan,
        "transitions_per_year": round(len(periods) / years, 1),
        "whipsaw_pct": round((periods["duration_days"] <= 5).mean() * 100, 1) if len(periods) else np.nan,
    }
    for r in REGIMES:
        m = x["regime"] == r
        out[f"days_{r}"] = int(m.sum())
        out[f"pct_days_{r}"] = round(m.mean() * 100, 1)
        out[f"mean_ret_{r}_pct"] = round(x.loc[m, "ret1"].mean() * 100, 3) if m.any() else np.nan
        out[f"sum_ret_{r}_pct"] = round(x.loc[m, "ret1"].sum() * 100, 2) if m.any() else np.nan
        out[f"pct_pos_{r}"] = round((x.loc[m, "ret1"] > 0).mean() * 100, 1) if m.any() else np.nan
    return out
