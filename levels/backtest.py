#!/usr/bin/env python3
"""Бэктест стратегии отскока от уровня на 15m-барах.

Вход: close сигнального бара (entry_ts = конец бара).
SL: за противоположной границей зоны уровня с запасом ``buffer_pct``.
TP: либо фиксированный процент, либо R-множитель от риска entry-SL.
Внутри бара при одновременном касании TP и SL побеждает SL (консервативно).
Проверка выходов идёт по high/low последующих баров; позиция одна.
Комиссия применяется дважды (вход и выход): ``fee_bps`` за сторону.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

BAR_MS = 15 * 60 * 1000


@dataclass(frozen=True)
class ExitConfig:
    buffer_pct: float = 0.001       # запас SL за границей уровня, доля цены
    tp_mode: str = "rr"             # "rr" (R-множитель риска) | "pct" (фикс. %)
    tp_value: float = 2.0           # RR или доля цены
    max_hold_bars: int = 32         # максимум удержания в 15m-барах
    fee_bps: float = 16.0           # комиссия за одну сторону, bps
    conservative_intrabar: bool = True
    max_gap_bars: int = 4           # разрыв > max_gap_bars баров -> выход по gap

    def validate(self) -> None:
        if self.buffer_pct < 0:
            raise ValueError("buffer_pct >= 0")
        if self.tp_mode not in ("rr", "pct"):
            raise ValueError("tp_mode: rr | pct")
        if self.tp_value <= 0 or self.max_hold_bars < 1:
            raise ValueError("tp_value/max_hold_bars должны быть положительны")


def _empty_independent(n: int) -> dict[str, np.ndarray]:
    return {
        "valid": np.zeros(n, dtype=bool),
        "exit_ts": np.zeros(n, dtype=np.int64),
        "exit_price": np.zeros(n, dtype=np.float64),
        "reason": np.full(n, "", dtype=object),
        "hold_sec": np.zeros(n, dtype=np.int64),
        "tp_price": np.zeros(n, dtype=np.float64),
        "sl_price": np.zeros(n, dtype=np.float64),
    }


def compute_independent_exits(
    bars: pd.DataFrame,
    events: pd.DataFrame,
    cfg: ExitConfig,
    max_gap_bars: int | None = None,
) -> dict[str, np.ndarray]:
    """Считает независимый выход для каждого события (без фильтра overlap).

    Возвращает массивы длины len(events). Для каждого события ``exit_ts`` —
    момент закрытия бара, на котором зафиксирован выход (или конец горизонта).
    """
    cfg.validate()
    gap_bars = cfg.max_gap_bars if max_gap_bars is None else int(max_gap_bars)
    n_ev = len(events)
    out = _empty_independent(n_ev)
    if n_ev == 0:
        return out

    ts = bars["ts"].to_numpy(dtype=np.int64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    n = len(ts)
    if n < 2:
        return out

    b = events["bar_idx"].to_numpy(dtype=np.int64)
    side = events["side"].to_numpy(dtype=np.int8)
    entry_px = events["entry_price"].to_numpy(dtype=np.float64)
    entry_ts = events["entry_ts"].to_numpy(dtype=np.int64)
    level_lower = events["level_lower"].to_numpy(dtype=np.float64)
    level_upper = events["level_upper"].to_numpy(dtype=np.float64)

    H = int(cfg.max_hold_bars)
    offs = np.arange(1, H + 1, dtype=np.int64)
    raw_idx = b[:, None] + offs[None, :]
    in_bounds = raw_idx < n
    idx = np.clip(raw_idx, 0, n - 1)
    horizon_ts = entry_ts + H * BAR_MS
    valid = in_bounds & (ts[idx] < horizon_ts[:, None])

    # Ближайший разрыв после каждого бара.
    gap_after = (ts[1:] - ts[:-1]) > (1 + gap_bars) * BAR_MS
    next_gap = np.full(n, n, dtype=np.int64)
    nearest = n
    for i in range(n - 2, -1, -1):
        if gap_after[i]:
            nearest = i
        next_gap[i] = nearest

    g = next_gap[np.clip(b, 0, n - 1)]
    gap_within = g < (b + H)
    # Если разрыв внутри горизонта, окно заканчивается баром g (включительно).
    valid &= (~gap_within[:, None]) | (raw_idx <= g[:, None])
    # Если b вне диапазона / после конца данных — нет валидных баров.
    valid &= (b < n - 1)[:, None]

    tp_price = np.full(n_ev, np.nan, dtype=np.float64)
    sl_price = np.full(n_ev, np.nan, dtype=np.float64)
    valid_ev = np.ones(n_ev, dtype=bool)
    valid_ev &= (entry_px > 0) & np.isfinite(entry_px) & (b >= 0) & (b < n)

    # SL всегда за уровнем с запасом.
    long_mask = side == 1
    short_mask = side == -1
    sl_price[long_mask] = level_lower[long_mask] * (1.0 - cfg.buffer_pct)
    sl_price[short_mask] = level_upper[short_mask] * (1.0 + cfg.buffer_pct)

    risk = np.where(
        long_mask,
        entry_px - sl_price,
        np.where(short_mask, sl_price - entry_px, np.nan),
    )
    if cfg.tp_mode == "rr":
        tp_price = entry_px + side.astype(np.float64) * cfg.tp_value * risk
    else:
        tp_price = entry_px * (1.0 + side.astype(np.float64) * cfg.tp_value)
    valid_ev &= np.isfinite(risk) & (risk > 0) & np.isfinite(tp_price) & (tp_price > 0)
    valid_ev &= (side == 1) | (side == -1)

    out["tp_price"] = tp_price
    out["sl_price"] = sl_price

    high_w = np.where(valid, high[idx], -np.inf)
    low_w = np.where(valid, low[idx], np.inf)
    close_w = np.where(valid, close[idx], np.nan)

    long2 = long_mask[:, None]
    tp_hits = np.where(long2, high_w >= tp_price[:, None], low_w <= tp_price[:, None])
    sl_hits = np.where(long2, low_w <= sl_price[:, None], high_w >= sl_price[:, None])
    tp_hits &= valid & valid_ev[:, None]
    sl_hits &= valid & valid_ev[:, None]

    rows = np.arange(n_ev)
    i_tp = np.argmax(tp_hits, axis=1)
    i_sl = np.argmax(sl_hits, axis=1)
    any_tp = tp_hits[rows, i_tp]
    any_sl = sl_hits[rows, i_sl]
    i_tp = np.where(any_tp, i_tp, -1)
    i_sl = np.where(any_sl, i_sl, -1)

    n_valid_bars = valid.sum(axis=1)
    last_off = n_valid_bars - 1
    has_bar = last_off >= 0
    last_off_clip = np.clip(last_off, 0, H - 1)
    last_idx = idx[rows, last_off_clip]

    # Выход по умолчанию: timeout / gap на последнем доступном баре.
    out["valid"] = valid_ev
    out["exit_price"] = np.where(has_bar, close[last_idx], entry_px)
    out["exit_ts"] = np.where(has_bar, ts[last_idx] + BAR_MS, entry_ts)
    reason = np.where(gap_within, "gap", "timeout").astype(object)
    out["reason"] = reason
    out["hold_sec"] = np.maximum(0, (out["exit_ts"] - entry_ts) // 1000)

    both = (i_tp >= 0) & (i_sl >= 0)
    only_tp = (i_tp >= 0) & (i_sl < 0)
    only_sl = (i_tp < 0) & (i_sl >= 0)
    tp_first = both & (i_tp < i_sl)
    sl_first = both & (i_sl < i_tp)
    tie = both & (i_tp == i_sl)

    if cfg.conservative_intrabar:
        win_tp = only_tp | tp_first
        win_sl = only_sl | sl_first | tie
    else:
        win_tp = only_tp | tp_first | tie
        win_sl = only_sl | sl_first

    if win_tp.any():
        r = np.flatnonzero(win_tp)
        k = i_tp[r]
        bar_i = idx[r, k]
        out["exit_price"][r] = tp_price[r]
        out["exit_ts"][r] = ts[bar_i] + BAR_MS
        out["reason"][r] = "tp"
        out["hold_sec"][r] = np.maximum(0, (out["exit_ts"][r] - entry_ts[r]) // 1000)
    if win_sl.any():
        r = np.flatnonzero(win_sl)
        k = i_sl[r]
        bar_i = idx[r, k]
        out["exit_price"][r] = sl_price[r]
        out["exit_ts"][r] = ts[bar_i] + BAR_MS
        out["reason"][r] = "sl"
        out["hold_sec"][r] = np.maximum(0, (out["exit_ts"][r] - entry_ts[r]) // 1000)

    return out


def _drawdown(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    eq = np.concatenate(([0.0], np.cumsum(pnl)))
    peak = np.maximum.accumulate(eq)
    return float(np.max(peak - eq))


def compute_trade_metrics(
    trades: pd.DataFrame,
    period_start_ts: int | None = None,
    period_end_ts: int | None = None,
    fee_bps: float = 16.0,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "num_trades": 0, "long_trades": 0, "short_trades": 0,
        "win_rate": 0.0, "profit_factor": 0.0, "expectancy_pct": 0.0,
        "net_pnl_pct": 0.0, "gross_pnl_pct": 0.0,
        "sharpe_trades": 0.0, "max_drawdown_pct": 0.0,
        "avg_hold_sec": 0.0, "tp_count": 0, "sl_count": 0,
        "timeout_count": 0, "gap_count": 0, "tp_rate": 0.0, "sl_rate": 0.0,
        "timeout_rate": 0.0, "gap_rate": 0.0,
        "max_consecutive_losses": 0, "trades_per_month": 0.0,
        "avg_win_pct": 0.0, "avg_loss_pct": 0.0,
        "avg_touches": 0.0, "avg_strength": 0.0,
    }
    if trades is None or trades.empty:
        return base
    pnl = trades["pnl_pct"].to_numpy(dtype=np.float64)
    n = len(pnl)
    gross = pnl + 2.0 * (fee_bps / 10000.0) * 100.0
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gp = float(wins.sum())
    gl = -float(losses.sum())
    pf = (999.0 if gp > 0 else 0.0) if gl <= 1e-12 else float(gp / gl)
    std = float(np.std(pnl, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(pnl) / std * np.sqrt(n)) if std > 1e-12 else 0.0
    mdd = _drawdown(pnl)

    reasons = trades["exit_reason"].to_numpy()
    tp_n = int((reasons == "tp").sum())
    sl_n = int((reasons == "sl").sum())
    to_n = int((reasons == "timeout").sum())
    gap_n = int((reasons == "gap").sum())
    signs = pnl < 0
    max_loss_streak = 0
    cur = 0
    for x in signs:
        if x:
            cur += 1
            max_loss_streak = max(max_loss_streak, cur)
        else:
            cur = 0

    period_days = 0.0
    if period_start_ts is not None and period_end_ts is not None:
        period_days = max(0.0, (int(period_end_ts) - int(period_start_ts)) / 86400000.0)
    tpm = (n / (period_days / 30.4375)) if period_days > 0 else 0.0

    sides = trades["side"].to_numpy()
    base.update(
        {
            "num_trades": int(n),
            "long_trades": int((sides == 1).sum()),
            "short_trades": int((sides == -1).sum()),
            "win_rate": float(len(wins) / n),
            "profit_factor": pf,
            "expectancy_pct": float(np.mean(pnl)),
            "net_pnl_pct": float(np.sum(pnl)),
            "gross_pnl_pct": float(np.sum(gross)),
            "sharpe_trades": sharpe,
            "max_drawdown_pct": mdd,
            "avg_hold_sec": float(trades["hold_sec"].mean()),
            "tp_count": tp_n,
            "sl_count": sl_n,
            "timeout_count": to_n,
            "gap_count": gap_n,
            "tp_rate": tp_n / n,
            "sl_rate": sl_n / n,
            "timeout_rate": to_n / n,
            "gap_rate": gap_n / n,
            "max_consecutive_losses": int(max_loss_streak),
            "trades_per_month": float(tpm),
            "avg_win_pct": float(wins.mean()) if len(wins) else 0.0,
            "avg_loss_pct": float(losses.mean()) if len(losses) else 0.0,
            "avg_touches": float(trades["touches"].mean()) if "touches" in trades else 0.0,
            "avg_strength": float(trades["strength"].mean()) if "strength" in trades else 0.0,
        }
    )
    return base


def select_non_overlapping(
    events: pd.DataFrame,
    indep: dict[str, np.ndarray],
    start_ts: int | None = None,
    end_ts: int | None = None,
    fee_bps: float = 16.0,
    bars: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Фильтрует сигналы по периоду и правилу «одна позиция за раз»."""
    n = len(events)
    if n == 0:
        empty = pd.DataFrame()
        return empty, compute_trade_metrics(empty, start_ts, end_ts, fee_bps)

    entry_ts = events["entry_ts"].to_numpy(dtype=np.int64)
    order = np.argsort(entry_ts, kind="mergesort")
    mask = indep["valid"].copy()
    if start_ts is not None:
        mask &= entry_ts >= int(start_ts)
    if end_ts is not None:
        mask &= entry_ts < int(end_ts)

    accepted: list[int] = []
    last_exit_ts = -1
    exit_ts_arr = indep["exit_ts"]
    for j in order:
        if not mask[j]:
            continue
        e = int(entry_ts[j])
        if e < last_exit_ts:
            continue
        accepted.append(int(j))
        last_exit_ts = int(exit_ts_arr[j])

    if not accepted:
        empty = pd.DataFrame()
        return empty, compute_trade_metrics(empty, start_ts, end_ts, fee_bps)

    acc = np.asarray(accepted, dtype=np.int64)
    side = events["side"].to_numpy(dtype=np.int8)[acc]
    epx = events["entry_price"].to_numpy(dtype=np.float64)[acc]
    xpx = indep["exit_price"][acc]
    gross_ret = side.astype(np.float64) * (xpx / epx - 1.0)
    fee = 2.0 * (fee_bps / 10000.0)
    pnl_pct = (gross_ret - fee) * 100.0

    cols: dict[str, Any] = {
        "entry_ts": entry_ts[acc],
        "exit_ts": indep["exit_ts"][acc],
        "side": side,
        "entry_price": epx,
        "exit_price": xpx,
        "pnl_pct": pnl_pct,
        "gross_pnl_pct": gross_ret * 100.0,
        "hold_sec": indep["hold_sec"][acc],
        "exit_reason": indep["reason"][acc],
        "sl_price": indep["sl_price"][acc],
        "tp_price": indep["tp_price"][acc],
    }
    keep = [
        "bar_idx", "signal_ts", "level_id", "level_center", "level_lower",
        "level_upper", "width_pct", "touches", "anchors", "false_breaks",
        "dwell_bars", "vol_ratio", "div_align", "strength", "break_up",
        "break_down", "body_ok", "strict_approach", "penetration_widths",
        "level_age_bars",
    ]
    for c in keep:
        if c in events.columns:
            cols[c] = events[c].to_numpy()[acc]
    trades = pd.DataFrame(cols)
    trades = trades.sort_values("entry_ts").reset_index(drop=True)

    # Закрываем сделки, вышедшие за границу периода walk-forward, по close
    # последнего бара перед границей (без использования будущего).
    if end_ts is not None and bars is not None and not trades.empty:
        ts_bar = bars["ts"].to_numpy(dtype=np.int64)
        close_bar = bars["close"].to_numpy(dtype=np.float64)
        idx_cut = int(np.searchsorted(ts_bar, int(end_ts), side="left")) - 1
        if idx_cut >= 0:
            close_cut = float(close_bar[idx_cut])
            clip_mask = trades["exit_ts"].to_numpy(dtype=np.int64) > int(end_ts)
            if clip_mask.any():
                trades.loc[clip_mask, "exit_price"] = close_cut
                trades.loc[clip_mask, "exit_ts"] = int(end_ts)
                trades.loc[clip_mask, "exit_reason"] = "timeout"
                e_ts = trades.loc[clip_mask, "entry_ts"].to_numpy(dtype=np.int64)
                trades.loc[clip_mask, "hold_sec"] = np.maximum(
                    0, (int(end_ts) - e_ts) // 1000
                )
                g = (
                    trades.loc[clip_mask, "side"].to_numpy(dtype=np.float64)
                    * (trades.loc[clip_mask, "exit_price"].to_numpy(dtype=np.float64)
                       / trades.loc[clip_mask, "entry_price"].to_numpy(dtype=np.float64) - 1.0)
                    * 100.0
                )
                trades.loc[clip_mask, "gross_pnl_pct"] = g
                trades.loc[clip_mask, "pnl_pct"] = g - 2.0 * fee_bps / 100.0

    trades["datetime"] = pd.to_datetime(trades["entry_ts"], unit="ms", utc=True)
    trades["risk_pct"] = (
        trades["side"] * (trades["entry_price"] - trades["sl_price"])
        / trades["entry_price"] * 100.0
    )
    return trades, compute_trade_metrics(trades, start_ts, end_ts, fee_bps)


def backtest_events(
    bars: pd.DataFrame,
    events: pd.DataFrame,
    cfg: ExitConfig,
    start_ts: int | None = None,
    end_ts: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    indep = compute_independent_exits(bars, events, cfg)
    return select_non_overlapping(
        events, indep, start_ts, end_ts, cfg.fee_bps, bars=bars
    )
