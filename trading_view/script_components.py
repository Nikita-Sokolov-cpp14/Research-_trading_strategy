#!/usr/bin/env python3
"""Python-реплики ключевых компонентов скриптов TradingView (BTCUSDT).

Реализованы только те части, которые можно проверить на истории:
  - Supertrend (5.txt)
  - Chandelier Exit (chandelier_exit.txt)
  - Donchian/Turtle channels (7.txt)
  - ZLSMA (8.txt)
  - Trend Indicator A / Heikin-Ashi MA (6.txt)
  - UT Bot state (my_script.txt, через utbot.py)
  - DIY-фильтры из 3.txt: EMA, RSI (level/MA/OB-OS), ADX/DMI, Choppiness,
    MACD trend (4.txt).
Точные значения Pine могут отличаться на прогреве (seed RMA/EMA), но логика
и причинность сохранены.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from trading_view.utbot import pine_atr, true_range, wilder_rma


def ema(values: np.ndarray, length: int) -> np.ndarray:
    return pd.Series(values, dtype="float64").ewm(span=int(length), adjust=False).mean().to_numpy()


def sma(values: np.ndarray, length: int) -> np.ndarray:
    return pd.Series(values, dtype="float64").rolling(int(length), min_periods=int(length)).mean().to_numpy()


def _first_finite_rma(values: np.ndarray, length: int) -> np.ndarray:
    """RMA, начиная с первого не-NaN значения (для производных рядов)."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(arr))
    if len(finite) < length:
        return out
    start = int(finite[0])
    seed = float(np.mean(arr[start:start + length]))
    out[start + length - 1] = seed
    alpha = 1.0 / float(length)
    for i in range(start + length, len(arr)):
        out[i] = out[i - 1] + alpha * (arr[i] - out[i - 1])
    return out


def supertrend(
    bars: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
    change_atr: bool = True,
) -> dict[str, np.ndarray]:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    n = len(bars)
    src = (high + low) / 2.0
    if change_atr:
        atr = pine_atr(bars, int(period))
    else:
        tr = true_range(high, low, close)
        atr = sma(tr, int(period))
    up_raw = src - float(multiplier) * atr
    dn_raw = src + float(multiplier) * atr
    up_adj = np.full(n, np.nan)
    dn_adj = np.full(n, np.nan)
    trend = np.ones(n, dtype=np.int8)
    for i in range(n):
        if i == 0 or not np.isfinite(up_adj[i - 1]):
            up_adj[i] = up_raw[i]
            dn_adj[i] = dn_raw[i]
            trend[i] = 1 if i == 0 else trend[i - 1]
            continue
        prev_up = up_adj[i - 1]
        prev_dn = dn_adj[i - 1]
        up_adj[i] = max(up_raw[i], prev_up) if close[i - 1] > prev_up else up_raw[i]
        dn_adj[i] = min(dn_raw[i], prev_dn) if close[i - 1] < prev_dn else dn_raw[i]
        t = trend[i - 1]
        if t == -1 and close[i] > prev_dn:
            t = 1
        elif t == 1 and close[i] < prev_up:
            t = -1
        trend[i] = t
    buy = (trend == 1) & (np.r_[1, trend[:-1]] == -1)
    sell = (trend == -1) & (np.r_[1, trend[:-1]] == 1)
    return {"dir": trend, "up": up_adj, "dn": dn_adj, "buy": buy, "sell": sell}


def chandelier_exit(
    bars: pd.DataFrame,
    length: int = 22,
    mult: float = 3.0,
    use_close: bool = True,
) -> dict[str, np.ndarray]:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    n = len(bars)
    atr = float(mult) * pine_atr(bars, int(length))
    src_high = close if use_close else high
    src_low = close if use_close else low
    highest = pd.Series(src_high).rolling(int(length), min_periods=1).max().to_numpy()
    lowest = pd.Series(src_low).rolling(int(length), min_periods=1).min().to_numpy()
    long_stop = highest - atr
    short_stop = lowest + atr
    long_prev = np.full(n, np.nan)
    short_prev = np.full(n, np.nan)
    direction = np.ones(n, dtype=np.int8)
    for i in range(n):
        if i == 0:
            long_prev[0] = long_stop[0]
            short_prev[0] = short_stop[0]
            direction[0] = 1
            continue
        lp = long_prev[i - 1]
        sp = short_prev[i - 1]
        long_stop[i] = max(long_stop[i], lp) if close[i - 1] > lp else long_stop[i]
        short_stop[i] = min(short_stop[i], sp) if close[i - 1] < sp else short_stop[i]
        d = direction[i - 1]
        if close[i] > sp:
            d = 1
        elif close[i] < lp:
            d = -1
        direction[i] = d
        long_prev[i] = long_stop[i]
        short_prev[i] = short_stop[i]
    buy = (direction == 1) & (np.r_[1, direction[:-1]] == -1)
    sell = (direction == -1) & (np.r_[1, direction[:-1]] == 1)
    return {"dir": direction, "buy": buy, "sell": sell,
            "long_stop": long_stop, "short_stop": short_stop}


def donchian_state(
    bars: pd.DataFrame,
    entry_len: int = 20,
    exit_len: int = 10,
) -> dict[str, np.ndarray]:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    n = len(bars)
    upper = pd.Series(high).rolling(int(entry_len), min_periods=int(entry_len)).max().to_numpy()
    lower = pd.Series(low).rolling(int(entry_len), min_periods=int(entry_len)).min().to_numpy()
    up_prev = np.r_[np.nan, upper[:-1]]
    lo_prev = np.r_[np.nan, lower[:-1]]
    buy_signal = np.isfinite(up_prev) & (high >= up_prev)
    sell_signal = np.isfinite(lo_prev) & (low <= lo_prev)
    state = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(n):
        if buy_signal[i]:
            cur = 1
        elif sell_signal[i]:
            cur = -1
        state[i] = cur
    return {
        "upper": upper, "lower": lower, "buy_signal": buy_signal,
        "sell_signal": sell_signal, "state": state,
    }


def rolling_linreg_endpoint(values: np.ndarray, length: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    L = int(length)
    if L < 2 or n < L:
        return out
    idx = np.arange(n, dtype=np.float64)
    y = np.where(np.isfinite(arr), arr, 0.0)
    valid = np.isfinite(arr).astype(np.float64)
    cs_y = np.r_[0.0, np.cumsum(y)]
    cs_jy = np.r_[0.0, np.cumsum(idx * y)]
    cs_v = np.r_[0.0, np.cumsum(valid)]
    sum_y = cs_y[L:] - cs_y[:-L]
    sum_jy = cs_jy[L:] - cs_jy[:-L]
    cnt = cs_v[L:] - cs_v[:-L]
    sum_x = L * (L - 1) / 2.0
    sum_x2 = L * (L - 1) * (2 * L - 1) / 6.0
    denom = L * sum_x2 - sum_x * sum_x
    for j in range(n - L + 1):
        if cnt[j] < L:
            continue
        t0 = j
        sum_xy = sum_jy[j] - t0 * sum_y[j]
        slope = (L * sum_xy - sum_x * sum_y[j]) / denom
        intercept = (sum_y[j] - slope * sum_x) / L
        out[j + L - 1] = intercept + slope * (L - 1)
    return out


def zlsma(bars: pd.DataFrame, length: int = 32) -> np.ndarray:
    close = bars["close"].to_numpy(dtype=np.float64)
    lsma = rolling_linreg_endpoint(close, int(length))
    lsma2 = rolling_linreg_endpoint(lsma, int(length))
    return lsma + (lsma - lsma2)


def heikin_ashi_series(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    op = bars["open"].to_numpy(dtype=np.float64)
    hi = bars["high"].to_numpy(dtype=np.float64)
    lo = bars["low"].to_numpy(dtype=np.float64)
    cl = bars["close"].to_numpy(dtype=np.float64)
    n = len(bars)
    hk_close = (op + hi + lo + cl) / 4.0
    hk_open = np.empty(n, dtype=np.float64)
    if n:
        hk_open[0] = (op[0] + cl[0]) / 2.0
        for i in range(1, n):
            hk_open[i] = (hk_open[i - 1] + hk_close[i - 1]) / 2.0
    hk_high = np.maximum(hi, np.maximum(hk_open, hk_close))
    hk_low = np.minimum(lo, np.minimum(hk_open, hk_close))
    return {"open": hk_open, "high": hk_high, "low": hk_low, "close": hk_close}


def trend_indicator_a(bars: pd.DataFrame, length: int = 9) -> dict[str, np.ndarray]:
    ha = heikin_ashi_series(bars)
    ma_open = ema(ha["open"], length)
    ma_close = ema(ha["close"], length)
    ma_high = ema(ha["high"], length)
    ma_low = ema(ha["low"], length)
    denom = ma_high - ma_low
    trend = np.divide(
        100.0 * (ma_close - ma_open), denom,
        out=np.zeros_like(denom), where=np.abs(denom) > 1e-12,
    )
    return {"trend": trend, "long": trend > 0, "short": trend < 0}


def wilder_rsi(values: np.ndarray, length: int = 14) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    delta = np.r_[np.nan, np.diff(arr)]
    up = pd.Series(np.maximum(delta, 0.0)).ewm(
        alpha=1.0 / length, adjust=False, min_periods=length
    ).mean().to_numpy()
    down = pd.Series(np.maximum(-delta, 0.0)).ewm(
        alpha=1.0 / length, adjust=False, min_periods=length
    ).mean().to_numpy()
    rsi = np.full(len(arr), np.nan)
    ok = np.isfinite(up) & np.isfinite(down)
    zero_down = ok & (down <= 1e-15)
    zero_both = ok & (up <= 1e-15) & (down <= 1e-15)
    rsi[zero_down] = 100.0
    rsi[zero_both] = 50.0
    normal = ok & ~zero_down & ~zero_both
    rs = up[normal] / down[normal]
    rsi[normal] = 100.0 - 100.0 / (1.0 + rs)
    return rsi


def rsi_conditions(
    bars: pd.DataFrame,
    length: int = 14,
    ma_length: int = 14,
    upper: float = 80.0,
    lower: float = 20.0,
    level: float = 50.0,
) -> dict[str, np.ndarray]:
    close = bars["close"].to_numpy(dtype=np.float64)
    rsi = wilder_rsi(close, length)
    rsi_ma = sma(rsi, ma_length)
    prev = np.r_[np.nan, rsi[:-1]]
    return {
        "rsi": rsi,
        "rsi_ma": rsi_ma,
        "level_long": rsi > level,
        "level_short": rsi < level,
        "ma_cross_long": rsi > rsi_ma,
        "ma_cross_short": rsi < rsi_ma,
        "exit_os_long": (rsi > lower) & (prev < lower),
        "exit_ob_short": (rsi < upper) & (prev > upper),
        "ma_rising": rsi_ma >= np.r_[np.nan, rsi_ma[:-1]],
        "ma_falling": rsi_ma <= np.r_[np.nan, rsi_ma[:-1]],
    }


def adx_dmi(
    bars: pd.DataFrame,
    di_len: int = 10,
    adx_len: int = 5,
) -> dict[str, np.ndarray]:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    up_move = np.r_[np.nan, np.diff(high)]
    down_move = -np.r_[np.nan, np.diff(low)]
    tr = true_range(high, low, close)
    tr_rma = _first_finite_rma(tr, int(di_len))
    plus_raw = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_raw = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_rma = _first_finite_rma(plus_raw, int(di_len))
    minus_rma = _first_finite_rma(minus_raw, int(di_len))
    di_plus = np.divide(100.0 * plus_rma, tr_rma, out=np.zeros_like(tr_rma), where=tr_rma > 0)
    di_minus = np.divide(100.0 * minus_rma, tr_rma, out=np.zeros_like(tr_rma), where=tr_rma > 0)
    total = di_plus + di_minus
    dx = np.divide(100.0 * np.abs(di_plus - di_minus), total,
                   out=np.zeros_like(total), where=total > 0)
    adx = _first_finite_rma(dx, int(adx_len))
    return {"adx": adx, "plus": di_plus, "minus": di_minus}


def choppiness_index(bars: pd.DataFrame, length: int = 14) -> np.ndarray:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    tr = true_range(high, low, bars["close"].to_numpy(dtype=np.float64))
    tr_sum = pd.Series(tr).rolling(int(length), min_periods=int(length)).sum().to_numpy()
    hh = pd.Series(high).rolling(int(length), min_periods=int(length)).max().to_numpy()
    ll = pd.Series(low).rolling(int(length), min_periods=int(length)).min().to_numpy()
    rng = np.where((hh - ll) > 0, hh - ll, np.nan)
    ci = 100.0 * np.log10(np.divide(tr_sum, rng)) / np.log10(float(length))
    return ci


def macd_state(bars: pd.DataFrame, fast: int = 12, slow: int = 26, signal_len: int = 9) -> dict[str, np.ndarray]:
    close = bars["close"].to_numpy(dtype=np.float64)
    macd = ema(close, fast) - ema(close, slow)
    signal = ema(macd, signal_len)
    return {"macd": macd, "signal": signal, "long": macd > signal, "short": macd < signal}


def ema_filter_state(bars: pd.DataFrame, length: int = 200) -> dict[str, np.ndarray]:
    close = bars["close"].to_numpy(dtype=np.float64)
    e = ema(close, length)
    return {"ema": e, "long": close > e, "short": close < e}
