#!/usr/bin/env python3
"""Сетка выходов и быстрая оценка стратегии по фолдам walk-forward.

Скрипт используется модулем ``run_research.py``. Здесь нет тяжёлых DataFrame
внутри горячего цикла: для каждого набора событий и конфигурации выхода
считаются независимые выходы, а затем метрики периода — по numpy-массивам.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import (
    BAR_MS,
    ExitConfig,
    compute_independent_exits,
)
from .level_model import load_bars

DAY_MS = 86_400_000

FILTER_NAMES = (
    "sb",
    "sb_touches3",
    "sb_div_align",
    "sb_div_opposite",
    "sb_high_volume",
    "sb_false_break",
)

BUFFERS = (0.0005, 0.001, 0.002, 0.004)
TP_SPECS = (
    ("rr", 1.0), ("rr", 2.0), ("rr", 3.0), ("rr", 5.0),
    ("pct", 0.01), ("pct", 0.02), ("pct", 0.05),
)
HOLDS = (32, 96, 192, 384)

# Базовая конфигурация, выбранная априори (не по результатам сетки).
BASELINE_SPEC: dict[str, Any] = {
    "width_pct": 0.004,
    "pivot_len": 4,
    "filter": "sb",
    "buffer_pct": 0.001,
    "tp_mode": "rr",
    "tp_value": 2.0,
    "max_hold_bars": 32,
}


def signal_filter_mask(events: pd.DataFrame, name: str) -> np.ndarray:
    """Маска сигнального фильтра поверх таблицы событий."""
    base = events["strict_approach"].to_numpy(dtype=bool) & events["body_ok"].to_numpy(dtype=bool)
    if name == "sb":
        return base
    if name == "sb_touches3":
        return base & (events["touches"].to_numpy() >= 3)
    if name == "sb_div_align":
        return base & (events["div_align"].to_numpy() > 0.05)
    if name == "sb_div_opposite":
        return base & (events["div_align"].to_numpy() < -0.05)
    if name == "sb_high_volume":
        return base & (events["vol_ratio"].to_numpy() > 1.5)
    if name == "sb_false_break":
        return base & events["false_break_this"].to_numpy(dtype=bool)
    raise ValueError(f"Неизвестный фильтр: {name}")


def build_exit_grid() -> list[ExitConfig]:
    grid = []
    for buf in BUFFERS:
        for mode, val in TP_SPECS:
            for hold in HOLDS:
                grid.append(
                    ExitConfig(
                        buffer_pct=buf,
                        tp_mode=mode,
                        tp_value=val,
                        max_hold_bars=hold,
                        fee_bps=16.0,
                        conservative_intrabar=True,
                        max_gap_bars=4,
                    )
                )
    return grid


def make_folds(
    bars: pd.DataFrame,
    train_days: int = 210,
    test_days: int = 90,
    n_folds: int = 7,
) -> list[dict[str, int]]:
    """Расширяющийся walk-forward: train [start, test_start), test [test_start, test_end)."""
    start_day = int(bars["ts"].iloc[0] // DAY_MS)
    origin = start_day * DAY_MS
    ts_end = int(bars["ts"].iloc[-1]) + BAR_MS
    folds = []
    for i in range(n_folds):
        test_start = origin + (train_days + i * test_days) * DAY_MS
        test_end = origin + (train_days + (i + 1) * test_days) * DAY_MS
        if test_start >= ts_end:
            break
        folds.append(
            {
                "fold": i,
                "train_start": origin,
                "train_end": test_start,
                "test_start": test_start,
                "test_end": min(test_end, ts_end),
            }
        )
    return folds


def _zero_metrics() -> dict[str, float]:
    return {
        "num_trades": 0,
        "gross_pnl_pct": 0.0,
        "net_pnl_pct": 0.0,
        "expectancy_pct": 0.0,
        "profit_factor": 0.0,
        "win_rate": 0.0,
        "sharpe_trades": 0.0,
        "max_drawdown_pct": 0.0,
        "avg_hold_sec": 0.0,
        "tp_count": 0,
        "sl_count": 0,
        "timeout_count": 0,
        "gap_count": 0,
    }


def fast_period_metrics(
    entry_ts: np.ndarray,
    indep: dict[str, np.ndarray],
    side: np.ndarray,
    entry_px: np.ndarray,
    start_ts: int | None,
    end_ts: int | None,
    fee_bps: float = 16.0,
    end_close_px: float | None = None,
) -> dict[str, Any]:
    """Одна позиция за раз + метрики за период, без создания DataFrame.

    Если сделка выходит за ``end_ts``, она принудительно закрывается по цене
    последнего бара перед границей периода (как в walk-forward backtest с
    ограничением периода), чтобы не было утечки будущего в train/test.
    """
    n = len(entry_ts)
    if n == 0:
        return _zero_metrics()
    # entry_ts монотонно возрастает (события отсортированы по signal_ts).
    if start_ts is None:
        lo = 0
    else:
        lo = int(np.searchsorted(entry_ts, int(start_ts), side="left"))
    if end_ts is None:
        hi = n
    else:
        hi = int(np.searchsorted(entry_ts, int(end_ts), side="left"))
    if lo >= hi:
        return _zero_metrics()

    valid = indep["valid"]
    exit_ts = indep["exit_ts"]
    accepted: list[int] = []
    last_exit = -1
    for j in range(lo, hi):
        if not valid[j]:
            continue
        e = int(entry_ts[j])
        if e < last_exit:
            continue
        accepted.append(j)
        last_exit = int(exit_ts[j])
    if not accepted:
        return _zero_metrics()

    a = np.asarray(accepted, dtype=np.int64)
    s = side[a].astype(np.float64)
    epx = entry_px[a]
    xpx = indep["exit_price"][a].copy()
    reason_eff = indep["reason"][a].copy()
    exit_ts_eff = exit_ts[a].copy()
    hold_eff = indep["hold_sec"][a].astype(np.float64)
    if end_ts is not None:
        clipped = exit_ts_eff > int(end_ts)
        if clipped.any():
            if end_close_px is None:
                raise ValueError("end_close_px обязателен для клиппинга на end_ts")
            xpx[clipped] = float(end_close_px)
            exit_ts_eff[clipped] = int(end_ts)
            reason_eff[clipped] = "timeout"
            hold_eff[clipped] = np.maximum(
                0.0, (int(end_ts) - entry_ts[a][clipped].astype(np.float64)) / 1000.0
            )
    gross = s * (xpx / epx - 1.0) * 100.0
    fee_pct_rt = 2.0 * float(fee_bps) / 100.0  # 16 bps/side -> 0.32% round-trip
    pnl = gross - fee_pct_rt
    count = len(a)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gp = float(wins.sum())
    gl = -float(losses.sum())
    if gl <= 1e-12:
        pf = 999.0 if gp > 0 else 0.0
    else:
        pf = gp / gl
    std = float(np.std(pnl, ddof=1)) if count > 1 else 0.0
    sharpe = float(np.mean(pnl) / std * np.sqrt(count)) if std > 1e-12 else 0.0
    eq = np.concatenate(([0.0], np.cumsum(pnl)))
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max(peak - eq))
    return {
        "num_trades": int(count),
        "gross_pnl_pct": float(gross.sum()),
        "net_pnl_pct": float(pnl.sum()),
        "expectancy_pct": float(pnl.mean()),
        "profit_factor": float(pf),
        "win_rate": float(len(wins) / count),
        "sharpe_trades": sharpe,
        "max_drawdown_pct": mdd,
        "avg_hold_sec": float(hold_eff.mean()),
        "tp_count": int((reason_eff == "tp").sum()),
        "sl_count": int((reason_eff == "sl").sum()),
        "timeout_count": int((reason_eff == "timeout").sum()),
        "gap_count": int((reason_eff == "gap").sum()),
    }


def _exit_key(cfg: ExitConfig) -> dict[str, Any]:
    return {
        "buffer_pct": cfg.buffer_pct,
        "tp_mode": cfg.tp_mode,
        "tp_value": cfg.tp_value,
        "max_hold_bars": cfg.max_hold_bars,
    }


def evaluate_event_table(
    task: tuple[float, int, str, str, int, int],
) -> pd.DataFrame:
    """Оценивает одну таблицу событий (width, pivot) по всей сетке.

    task = (width_pct, pivot_len, bars_path, events_path, train_days, test_days,
            n_folds). Возвращает широкую таблицу: одна строка = (filter, exit).
    """
    width_pct, pivot_len, bars_path, events_path, train_days, test_days, n_folds = task
    bars = load_bars(bars_path)
    events = pd.read_parquet(events_path)
    folds = make_folds(bars, train_days=train_days, test_days=test_days, n_folds=n_folds)
    bars_ts = bars["ts"].to_numpy(dtype=np.int64)
    bars_close = bars["close"].to_numpy(dtype=np.float64)

    def _end_close(cutoff: int) -> float:
        idx = int(np.searchsorted(bars_ts, int(cutoff), side="left")) - 1
        if idx < 0:
            return float(bars_close[0])
        return float(bars_close[idx])

    fold_end_close = {
        fd["fold"]: (
            _end_close(fd["train_end"]),
            _end_close(fd["test_end"]),
        )
        for fd in folds
    }

    base_mask = (
        events["strict_approach"].to_numpy(dtype=bool)
        & events["body_ok"].to_numpy(dtype=bool)
    )
    ev_base = events.loc[base_mask].reset_index(drop=True)
    if ev_base.empty:
        return pd.DataFrame()
    filter_masks = {name: signal_filter_mask(ev_base, name) for name in FILTER_NAMES}
    entry_ts_base = ev_base["entry_ts"].to_numpy(dtype=np.int64)
    side_base = ev_base["side"].to_numpy(dtype=np.int8)
    entry_px_base = ev_base["entry_price"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for ec in build_exit_grid():
        indep_base = compute_independent_exits(bars, ev_base, ec)
        exit_key = _exit_key(ec)
        for fname, fmask in filter_masks.items():
            idx = np.flatnonzero(fmask)
            if len(idx) == 0:
                continue
            entry_ts = entry_ts_base[idx]
            side = side_base[idx]
            entry_px = entry_px_base[idx]
            sub_indep = {
                k: (arr[idx] if isinstance(arr, np.ndarray) else arr)
                for k, arr in indep_base.items()
            }
            full = fast_period_metrics(
                entry_ts, sub_indep, side, entry_px, None, None, ec.fee_bps
            )
            row: dict[str, Any] = {
                "width_pct": width_pct,
                "pivot_len": pivot_len,
                "filter": fname,
                **exit_key,
            }
            for k, v in full.items():
                row[f"full_{k}"] = v
            for fd in folds:
                fi = fd["fold"]
                tr_close, te_close = fold_end_close[fi]
                tr = fast_period_metrics(
                    entry_ts, sub_indep, side, entry_px,
                    fd["train_start"], fd["train_end"], ec.fee_bps,
                    end_close_px=tr_close,
                )
                te = fast_period_metrics(
                    entry_ts, sub_indep, side, entry_px,
                    fd["test_start"], fd["test_end"], ec.fee_bps,
                    end_close_px=te_close,
                )
                for k, v in tr.items():
                    row[f"train_f{fi}_{k}"] = v
                for k, v in te.items():
                    row[f"test_f{fi}_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)
