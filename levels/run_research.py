#!/usr/bin/env python3
"""Полное исследование стратегии отскока от горизонтальных уровней BTCUSDT.

Этапы:
1. Строит/читает 15m-бары из 1s-агрегата.
2. Генерирует каузальные события уровней для сетки толщин (0.2..1.0%) и
   фракталов (4/8/12 баров).
3. Event study: форвардные доходности по фильтрам и горизонтам, абляции
   инвалидации и признаков.
4. Бэктест сетки TP/SL/буфера/hold и walk-forward отбор (expanding,
   210 дней train, 7×90 дней test).
5. Сохраняет все таблицы в levels/results/ и auto_summary.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Позволяет запускать как `python3 levels/run_research.py` из корня репозитория.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from levels.backtest import (  # noqa: E402
    BAR_MS,
    ExitConfig,
    backtest_events,
    compute_independent_exits,
    compute_trade_metrics,
)
from levels.build_bars import build_bars  # noqa: E402
from levels.grid_eval import (  # noqa: E402
    BASELINE_SPEC,
    DAY_MS,
    FILTER_NAMES,
    fast_period_metrics,
    evaluate_event_table,
    make_folds,
    signal_filter_mask,
)
from levels.level_model import LevelConfig, detect_levels, load_bars  # noqa: E402

LEVELS_DIR = Path(__file__).resolve().parent
CACHE_DIR = LEVELS_DIR / "cache"
RESULTS_DIR = LEVELS_DIR / "results"
EVENTS_DIR = CACHE_DIR / "events"
BARS_PATH = CACHE_DIR / "BTCUSDT_15m.csv"
SOURCE_1S = Path(
    "/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv"
)

WIDTHS = (0.002, 0.004, 0.006, 0.008, 0.010)
PIVOTS = (4, 8, 12)
TRAIN_DAYS = 210
TEST_DAYS = 90
N_FOLDS = 7
MIN_TRAIN_TRADES = 15
PRIMARY_FEE = 16.0
FEES = (0.0, 5.5, 16.0)
HORIZONS = (1, 4, 16, 32, 96, 192)


def _event_path(width: float, pivot: int) -> Path:
    return EVENTS_DIR / f"ev_w{int(round(width * 10000)):03d}_p{pivot:02d}.parquet"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    raise TypeError(f"not serializable: {type(obj)}")


def _md_table(df: pd.DataFrame, cols: list[str] | None = None, max_rows: int | None = None) -> str:
    d = df.copy()
    if cols is not None:
        d = d[[c for c in cols if c in d.columns]]
    if max_rows is not None:
        d = d.head(max_rows)
    if d.empty:
        return "(пусто)\n"
    def fmt(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            if pd.isna(v):
                return ""
            if abs(v) >= 100:
                return f"{v:.1f}"
            if abs(v) >= 1:
                return f"{v:.2f}"
            return f"{v:.3f}"
        if isinstance(v, (bool, np.bool_)):
            return "да" if v else "нет"
        return str(v)
    lines = ["| " + " | ".join(d.columns) + " |",
             "| " + " | ".join(["---"] * len(d.columns)) + " |"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(x) for x in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Workers (top-level для ProcessPoolExecutor)
# --------------------------------------------------------------------------
def _generate_event_task(task: tuple[float, int, str, str]) -> dict[str, Any]:
    width, pivot, bars_path, out_path = task
    bars = load_bars(bars_path)
    events, levels, summary = detect_levels(
        bars, LevelConfig(width_pct=width, pivot_len=pivot)
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(out_path, index=False)
    reasons = {}
    if not levels.empty:
        reasons = {
            str(k): int(v)
            for k, v in levels["invalid_reason"].fillna("active").value_counts().items()
        }
    return {
        "width_pct": width,
        "pivot_len": pivot,
        "n_levels": int(summary["n_levels"]),
        "n_levels_invalidated": int(summary["n_levels_invalidated"]),
        "n_events": int(summary["n_events"]),
        "invalid_both2": int(reasons.get("both2", 0)),
        "invalid_whipsaw": int(reasons.get("whipsaw", 0)),
        "invalid_idle": int(reasons.get("idle", 0)),
        "still_active": int(reasons.get("active", 0)),
    }


def _invalidation_task(task: tuple[str, float, int, str]) -> dict[str, Any]:
    mode, width, pivot, bars_path = task
    bars = load_bars(bars_path)
    events, levels, summary = detect_levels(
        bars,
        LevelConfig(width_pct=width, pivot_len=pivot, invalidation=mode),
    )
    base = events[
        events["strict_approach"].to_numpy(dtype=bool)
        & events["body_ok"].to_numpy(dtype=bool)
    ].reset_index(drop=True)
    row: dict[str, Any] = {
        "invalidation": mode,
        "n_levels": int(summary["n_levels"]),
        "n_levels_invalidated": int(summary["n_levels_invalidated"]),
        "n_events_all": int(summary["n_events"]),
        "n_sb": int(len(base)),
    }
    if not base.empty:
        close = bars["close"].to_numpy(dtype=np.float64)
        n = len(close)
        b = base["bar_idx"].to_numpy(dtype=np.int64)
        for h in (16, 96):
            fwd = (
                close[np.minimum(b + h, n - 1)] / close[b] - 1.0
            ) * 100.0 * base["side"].to_numpy()
            row[f"fwd{h}_mean_pct"] = float(fwd.mean())
        cfg = ExitConfig(0.001, "rr", 2.0, 32, PRIMARY_FEE)
        indep = compute_independent_exits(bars, base, cfg)
        m = fast_period_metrics(
            base["entry_ts"].to_numpy(dtype=np.int64), indep,
            base["side"].to_numpy(dtype=np.int8),
            base["entry_price"].to_numpy(dtype=np.float64),
            None, None, PRIMARY_FEE,
        )
        row.update(
            {
                "baseline_trades": m["num_trades"],
                "baseline_gross_pct": m["gross_pnl_pct"],
                "baseline_net16_pct": m["net_pnl_pct"],
                "baseline_pf": m["profit_factor"],
                "baseline_win_rate": m["win_rate"],
            }
        )
    return row


# --------------------------------------------------------------------------
# Event study и абляции
# --------------------------------------------------------------------------
def _study_filter_masks(ev: pd.DataFrame) -> dict[str, np.ndarray]:
    base = (
        ev["strict_approach"].to_numpy(dtype=bool)
        & ev["body_ok"].to_numpy(dtype=bool)
    )
    return {
        "all_events": np.ones(len(ev), dtype=bool),
        "all_strict": ev["strict_approach"].to_numpy(dtype=bool),
        "sb": base,
        "sb_touches3": base & (ev["touches"].to_numpy() >= 3),
        "sb_touches4": base & (ev["touches"].to_numpy() >= 4),
        "sb_div_align": base & (ev["div_align"].to_numpy() > 0.05),
        "sb_div_opposite": base & (ev["div_align"].to_numpy() < -0.05),
        "sb_high_volume": base & (ev["vol_ratio"].to_numpy() > 1.5),
        "sb_false_break": base & ev["false_break_this"].to_numpy(dtype=bool),
        "sb_dwell8": base & (ev["dwell_bars"].to_numpy() >= 8),
    }


def _add_forward_returns(bars: pd.DataFrame, ev: pd.DataFrame, horizons: tuple[int, ...]) -> dict[int, np.ndarray]:
    close = bars["close"].to_numpy(dtype=np.float64)
    n = len(close)
    b = ev["bar_idx"].to_numpy(dtype=np.int64)
    side = ev["side"].to_numpy(dtype=np.float64)
    return {
        h: (close[np.minimum(b + h, n - 1)] / close[b] - 1.0) * 100.0 * side
        for h in horizons
    }


def build_event_study(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    year_rows = []
    for width in WIDTHS:
        for pivot in PIVOTS:
            ev = pd.read_parquet(_event_path(width, pivot))
            if ev.empty:
                continue
            fwd = _add_forward_returns(bars, ev, HORIZONS)
            masks = _study_filter_masks(ev)
            side = ev["side"].to_numpy()
            for fname, mask in masks.items():
                if not mask.any():
                    continue
                loc = np.flatnonzero(mask)
                for h in HORIZONS:
                    x = fwd[h][loc]
                    n = len(x)
                    mean = float(np.mean(x))
                    std = float(np.std(x, ddof=1)) if n > 1 else 0.0
                    long_m = x[side[loc] == 1]
                    short_m = x[side[loc] == -1]
                    rows.append(
                        {
                            "width_pct": width,
                            "pivot_len": pivot,
                            "filter": fname,
                            "horizon_bars": h,
                            "horizon_hours": h * 15 / 60.0,
                            "n": n,
                            "n_long": int(len(long_m)),
                            "n_short": int(len(short_m)),
                            "mean_pct": mean,
                            "median_pct": float(np.median(x)),
                            "std_pct": std,
                            "t_stat": float(mean / (std / np.sqrt(n))) if std > 1e-12 else 0.0,
                            "pos_rate": float(np.mean(x > 0)),
                            "long_mean_pct": float(np.mean(long_m)) if len(long_m) else 0.0,
                            "short_mean_pct": float(np.mean(short_m)) if len(short_m) else 0.0,
                        }
                    )
            # Годовая устойчивость для ключевых фильтров и горизонтов.
            years = pd.to_datetime(ev["signal_ts"], unit="ms", utc=True).dt.year.to_numpy()
            for fname in ("sb", "sb_div_align", "sb_div_opposite", "sb_high_volume", "sb_false_break"):
                mask = masks[fname]
                for year in sorted(np.unique(years)):
                    lm = mask & (years == year)
                    if not lm.any():
                        continue
                    for h in (16, 96):
                        x = fwd[h][lm]
                        year_rows.append(
                            {
                                "width_pct": width,
                                "pivot_len": pivot,
                                "filter": fname,
                                "year": int(year),
                                "horizon_bars": h,
                                "n": int(len(x)),
                                "mean_pct": float(np.mean(x)),
                                "median_pct": float(np.median(x)),
                                "pos_rate": float(np.mean(x > 0)),
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(year_rows)


def build_feature_ablation(bars: pd.DataFrame) -> pd.DataFrame:
    width, pivot = 0.004, 4
    ev = pd.read_parquet(_event_path(width, pivot)).reset_index(drop=True)
    fwd = _add_forward_returns(bars, ev, (16, 96))
    masks = _study_filter_masks(ev)
    # Добавим верхний квартиль силы как описательный фильтр.
    base_mask = masks["sb"]
    if base_mask.any():
        thr = float(np.quantile(ev.loc[base_mask, "strength"], 0.75))
        masks["sb_strength_top25"] = base_mask & (ev["strength"].to_numpy() >= thr)
    else:
        masks["sb_strength_top25"] = base_mask
    cfg = ExitConfig(0.001, "rr", 2.0, 32, PRIMARY_FEE)
    rows = []
    for fname, mask in masks.items():
        if not mask.any():
            continue
        loc = np.flatnonzero(mask)
        sub = ev.iloc[loc].reset_index(drop=True)
        indep = compute_independent_exits(bars, sub, cfg)
        m = fast_period_metrics(
            sub["entry_ts"].to_numpy(dtype=np.int64), indep,
            sub["side"].to_numpy(dtype=np.int8),
            sub["entry_price"].to_numpy(dtype=np.float64),
            None, None, PRIMARY_FEE,
        )
        n = int(m["num_trades"])
        gross = float(m["gross_pnl_pct"])
        rows.append(
            {
                "filter": fname,
                "n_events": int(mask.sum()),
                "n_trades": n,
                "fwd16_mean_pct": float(fwd[16][loc].mean()),
                "fwd96_mean_pct": float(fwd[96][loc].mean()),
                "baseline_gross_pct": gross,
                "net0_pct": gross,
                "net5p5_pct": gross - n * 2 * 5.5 / 100.0,
                "net16_pct": float(m["net_pnl_pct"]),
                "expectancy_net16_pct": float(m["expectancy_pct"]),
                "profit_factor": float(m["profit_factor"]),
                "win_rate": float(m["win_rate"]),
                "tp_rate": (m["tp_count"] / n) if n else 0.0,
                "sl_rate": (m["sl_count"] / n) if n else 0.0,
                "timeout_rate": (m["timeout_count"] / n) if n else 0.0,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Сводки по сетке
# --------------------------------------------------------------------------
CONFIG_COLS = [
    "width_pct", "pivot_len", "filter", "buffer_pct",
    "tp_mode", "tp_value", "max_hold_bars",
]


def build_grid_summary(grid: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    test_n = np.zeros((len(grid), n_folds), dtype=np.int64)
    test_gross = np.zeros((len(grid), n_folds), dtype=np.float64)
    test_net = np.zeros((len(grid), n_folds), dtype=np.float64)
    for i in range(n_folds):
        test_n[:, i] = grid[f"test_f{i}_num_trades"].to_numpy(dtype=np.int64)
        test_gross[:, i] = grid[f"test_f{i}_gross_pnl_pct"].to_numpy(dtype=np.float64)
        test_net[:, i] = grid[f"test_f{i}_net_pnl_pct"].to_numpy(dtype=np.float64)

    full_n = grid["full_num_trades"].to_numpy(dtype=np.int64)
    full_gross = grid["full_gross_pnl_pct"].to_numpy(dtype=np.float64)
    full_net = grid["full_net_pnl_pct"].to_numpy(dtype=np.float64)

    out = grid[CONFIG_COLS].copy()
    out["full_num_trades"] = full_n
    out["full_gross_pnl_pct"] = full_gross
    out["full_net_pnl_pct"] = full_net
    out["full_net_pnl_pct_5p5"] = full_gross - full_n * 2 * 5.5 / 100.0
    out["full_net_pnl_pct_0"] = full_gross
    out["full_expectancy_pct"] = grid["full_expectancy_pct"]
    out["full_profit_factor"] = grid["full_profit_factor"]
    out["full_win_rate"] = grid["full_win_rate"]
    out["full_sharpe_trades"] = grid["full_sharpe_trades"]
    out["full_max_drawdown_pct"] = grid["full_max_drawdown_pct"]
    out["full_tp_count"] = grid["full_tp_count"]
    out["full_sl_count"] = grid["full_sl_count"]
    out["full_timeout_count"] = grid["full_timeout_count"]
    out["full_gap_count"] = grid["full_gap_count"]
    out["full_avg_hold_sec"] = grid["full_avg_hold_sec"]

    total_n = test_n.sum(axis=1)
    total_gross = test_gross.sum(axis=1)
    total_net16 = total_gross - total_n * 2 * 16.0 / 100.0
    out["test_num_trades"] = total_n
    out["test_gross_pnl_pct"] = total_gross
    out["test_net_pnl_pct"] = total_net16
    out["test_net_pnl_pct_5p5"] = total_gross - total_n * 2 * 5.5 / 100.0
    out["test_net_pnl_pct_0"] = total_gross
    out["test_expectancy_pct"] = np.divide(
        total_net16, total_n, out=np.zeros(len(grid), dtype=np.float64),
        where=total_n > 0,
    )
    out["test_pos_folds"] = ((test_n > 0) & (test_net > 0)).sum(axis=1)
    out["test_neg_folds"] = ((test_n > 0) & (test_net < 0)).sum(axis=1)
    med = np.full(len(grid), np.nan)
    for i in range(len(grid)):
        vals = test_net[i][test_n[i] > 0]
        if len(vals):
            med[i] = float(np.median(vals))
    out["test_median_fold_net_pct"] = np.where(np.isnan(med), 0.0, med)
    return out


def _summarize_group(g: pd.DataFrame) -> dict[str, Any]:
    elig = g[g["test_num_trades"] >= 30]
    return {
        "configs": int(len(g)),
        "configs_oos_ge30": int(len(elig)),
        "median_full_net16": float(g["full_net_pnl_pct"].median()),
        "max_full_net16": float(g["full_net_pnl_pct"].max()),
        "max_full_gross": float(g["full_gross_pnl_pct"].max()),
        "best_full_net_config": g.loc[g["full_net_pnl_pct"].idxmax(), CONFIG_COLS].to_dict()
        if len(g) else {},
        "median_test_net16": float(elig["test_net_pnl_pct"].median()) if len(elig) else 0.0,
        "mean_test_net16": float(elig["test_net_pnl_pct"].mean()) if len(elig) else 0.0,
        "max_test_net16": float(elig["test_net_pnl_pct"].max()) if len(elig) else 0.0,
        "max_test_gross": float(elig["test_gross_pnl_pct"].max()) if len(elig) else 0.0,
        "oos_positive16_rate": float((elig["test_net_pnl_pct"] > 0).mean()) if len(elig) else 0.0,
        "oos_positive_gross_rate": float((elig["test_gross_pnl_pct"] > 0).mean()) if len(elig) else 0.0,
        "oos_positive_5p5_rate": float((elig["test_net_pnl_pct_5p5"] > 0).mean()) if len(elig) else 0.0,
    }


def build_group_summaries(grid_summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    width_rows = []
    for w, g in grid_summary.groupby("width_pct"):
        row = {"width_pct": float(w), **_summarize_group(g)}
        # Лучшая OOS-конфигурация по net16 при >=30 сделках.
        elig = g[g["test_num_trades"] >= 30]
        if len(elig):
            best = elig.loc[elig["test_net_pnl_pct"].idxmax()]
            row["best_test_net_config"] = json.dumps(
                {k: best[k] for k in CONFIG_COLS}, default=_json_default, ensure_ascii=False
            )
            row["best_test_net_trades"] = int(best["test_num_trades"])
        width_rows.append(row)
    width_df = pd.DataFrame(width_rows)

    filt_rows = []
    for f, g in grid_summary.groupby("filter"):
        row = {"filter": f, **_summarize_group(g)}
        elig = g[g["test_num_trades"] >= 30]
        if len(elig):
            best = elig.loc[elig["test_net_pnl_pct"].idxmax()]
            row["best_test_net_config"] = json.dumps(
                {k: best[k] for k in CONFIG_COLS}, default=_json_default, ensure_ascii=False
            )
            row["best_test_net_trades"] = int(best["test_num_trades"])
        filt_rows.append(row)
    filter_df = pd.DataFrame(filt_rows)

    exit_rows = []
    for keys, g in grid_summary.groupby(
        ["buffer_pct", "tp_mode", "tp_value", "max_hold_bars"], dropna=False
    ):
        buf, mode, val, hold = keys
        s = _summarize_group(g)
        s.pop("best_full_net_config", None)
        exit_rows.append(
            {"buffer_pct": buf, "tp_mode": mode, "tp_value": val,
             "max_hold_bars": hold, **s}
        )
    exit_df = pd.DataFrame(exit_rows)
    return width_df, filter_df, exit_df


def select_walk_forward(
    grid: pd.DataFrame,
    folds: list[dict[str, int]],
    min_train_trades: int = MIN_TRAIN_TRADES,
) -> pd.DataFrame:
    rows = []
    for method in ("gated", "ungated"):
        for fd in folds:
            i = fd["fold"]
            tr_n = grid[f"train_f{i}_num_trades"].to_numpy(dtype=np.int64)
            tr_exp = grid[f"train_f{i}_expectancy_pct"].to_numpy(dtype=np.float64)
            tr_pf = grid[f"train_f{i}_profit_factor"].to_numpy(dtype=np.float64)
            tr_net = grid[f"train_f{i}_net_pnl_pct"].to_numpy(dtype=np.float64)
            mask = tr_n >= int(min_train_trades)
            if method == "gated":
                mask &= (tr_exp > 0.0) & (tr_pf > 1.0)
            rec: dict[str, Any] = {
                "method": method,
                "fold": int(i),
                "train_start": int(fd["train_start"]),
                "train_end": int(fd["train_end"]),
                "test_start": int(fd["test_start"]),
                "test_end": int(fd["test_end"]),
                "train_start_date": str(pd.to_datetime(fd["train_start"], unit="ms", utc=True)),
                "test_start_date": str(pd.to_datetime(fd["test_start"], unit="ms", utc=True)),
                "test_end_date": str(pd.to_datetime(fd["test_end"], unit="ms", utc=True)),
                "n_candidates": int(mask.sum()),
                "selected": False,
            }
            if mask.any():
                cand_idx = np.flatnonzero(mask)
                order = np.lexsort(
                    (-tr_n[cand_idx], -tr_net[cand_idx], -tr_exp[cand_idx])
                )
                idx = int(cand_idx[order[0]])
                r = grid.iloc[idx]
                rec.update({k: r[k] for k in CONFIG_COLS})
                rec["selected"] = True
                for pref in ("train", "test"):
                    for metric in (
                        "num_trades", "gross_pnl_pct", "net_pnl_pct",
                        "expectancy_pct", "profit_factor", "win_rate",
                        "sharpe_trades", "max_drawdown_pct", "avg_hold_sec",
                        "tp_count", "sl_count", "timeout_count",
                    ):
                        rec[f"{pref}_{metric}"] = r[f"{pref}_f{i}_{metric}"]
            else:
                for k in CONFIG_COLS:
                    rec[k] = np.nan
                for pref in ("train", "test"):
                    for metric in (
                        "num_trades", "gross_pnl_pct", "net_pnl_pct",
                        "expectancy_pct", "profit_factor", "win_rate",
                        "sharpe_trades", "max_drawdown_pct", "avg_hold_sec",
                        "tp_count", "sl_count", "timeout_count",
                    ):
                        rec[f"{pref}_{metric}"] = 0.0
            rows.append(rec)
    return pd.DataFrame(rows)


def _load_filtered_events(width: float, pivot: int, filter_name: str) -> pd.DataFrame:
    ev = pd.read_parquet(_event_path(width, pivot))
    mask = signal_filter_mask(ev, filter_name)
    return ev.loc[mask].reset_index(drop=True)


def _exit_cfg_from_row(row: pd.Series | dict[str, Any], fee_bps: float = PRIMARY_FEE) -> ExitConfig:
    return ExitConfig(
        buffer_pct=float(row["buffer_pct"]),
        tp_mode=str(row["tp_mode"]),
        tp_value=float(row["tp_value"]),
        max_hold_bars=int(row["max_hold_bars"]),
        fee_bps=fee_bps,
        conservative_intrabar=True,
    )


def _metrics_for_fee(
    trades: pd.DataFrame,
    fee_bps: float,
    period_start: int | None,
    period_end: int | None,
) -> dict[str, Any]:
    if trades.empty:
        return compute_trade_metrics(trades, period_start, period_end, fee_bps)
    t = trades.copy()
    gross = t["gross_pnl_pct"].to_numpy(dtype=np.float64)
    t["pnl_pct"] = gross - 2.0 * fee_bps / 100.0
    return compute_trade_metrics(t, period_start, period_end, fee_bps)


def collect_trades_for_rows(
    bars: pd.DataFrame,
    rows: pd.DataFrame,
    fee_bps: float = PRIMARY_FEE,
) -> pd.DataFrame:
    parts = []
    for _, row in rows.iterrows():
        if not bool(row.get("selected", False)):
            continue
        ev = _load_filtered_events(float(row["width_pct"]), int(row["pivot_len"]), str(row["filter"]))
        cfg = _exit_cfg_from_row(row, fee_bps)
        tr, _ = backtest_events(
            bars, ev, cfg,
            start_ts=int(row["test_start"]), end_ts=int(row["test_end"]),
        )
        if not tr.empty:
            tr["fold"] = int(row["fold"])
            parts.append(tr)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values("entry_ts").reset_index(drop=True)


def evaluate_baseline(bars: pd.DataFrame, folds: list[dict[str, int]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ev = _load_filtered_events(
        float(BASELINE_SPEC["width_pct"]),
        int(BASELINE_SPEC["pivot_len"]),
        str(BASELINE_SPEC["filter"]),
    )
    cfg = _exit_cfg_from_row(BASELINE_SPEC, PRIMARY_FEE)
    full_trades, _ = backtest_events(bars, ev, cfg)
    oos_parts = []
    for fd in folds:
        tr, _ = backtest_events(
            bars, ev, cfg,
            start_ts=int(fd["test_start"]), end_ts=int(fd["test_end"]),
        )
        if not tr.empty:
            tr["fold"] = int(fd["fold"])
            oos_parts.append(tr)
    oos_trades = pd.concat(oos_parts, ignore_index=True) if oos_parts else pd.DataFrame()
    info: dict[str, Any] = {"config": dict(BASELINE_SPEC)}
    p_start, p_end = folds[0]["test_start"], folds[-1]["test_end"]
    for label, tr, ps, pe in [
        ("full", full_trades, None, None),
        ("oos", oos_trades, p_start, p_end),
    ]:
        info[label] = {}
        for fee in FEES:
            info[label][f"fee_{fee}"] = _metrics_for_fee(tr, fee, ps, pe)
    return full_trades, oos_trades, info


def build_auto_summary(
    summary: dict[str, Any],
    width_df: pd.DataFrame,
    filter_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    inval_df: pd.DataFrame,
    top_net: pd.DataFrame,
    top_gross: pd.DataFrame,
    wf_sel: pd.DataFrame,
    baseline_info: dict[str, Any],
    oos_dist: dict[str, Any],
) -> str:
    L: list[str] = []
    L.append("# Автосводка исследования уровней BTCUSDT 15m\n")
    L.append(
        f"- Данные: {summary['data']['start']} .. {summary['data']['end']}, "
        f"15m-баров: {summary['data']['n_bars']:,}\n"
        f"- Комиссия: {PRIMARY_FEE} bps/сторона (round-trip {2*PRIMARY_FEE/100:.2f}%); "
        "консервативно: при касании TP и SL в одном баре побеждает SL.\n"
        f"- Walk-forward: expanding, train {TRAIN_DAYS}д, {N_FOLDS}×{TEST_DAYS}д test.\n"
    )
    L.append("\n## 1. Толщина уровня (сетка, OOS test)\n")
    cols = [
        "width_pct", "configs", "configs_oos_ge30", "median_full_net16",
        "max_full_net16", "max_full_gross", "median_test_net16",
        "max_test_net16", "oos_positive16_rate", "oos_positive_gross_rate",
    ]
    L.append(_md_table(width_df, cols))
    L.append("\n## 2. Фильтры признаков (сетка, OOS test)\n")
    fcols = [
        "filter", "configs", "median_full_net16", "max_full_net16",
        "max_full_gross", "median_test_net16", "max_test_net16",
        "oos_positive16_rate", "oos_positive_gross_rate",
    ]
    L.append(_md_table(filter_df, fcols))
    L.append("\n## 3. Абляция признаков (width=0.4%, pivot=4, baseline RR2/h32)\n")
    L.append(_md_table(feat_df))
    L.append("\n## 4. Инвалидация уровня\n")
    L.append(_md_table(inval_df))
    L.append("\n## 5. Baseline (априорная конфигурация)\n")
    b = baseline_info
    br = []
    for label, name in [("full", "full"), ("oos", "OOS 7×90д")]:
        for fee in FEES:
            m = b[label][f"fee_{fee}"]
            br.append(
                {
                    "period": name, "fee_bps": fee, "trades": m["num_trades"],
                    "gross_pct": m["gross_pnl_pct"], "net_pct": m["net_pnl_pct"],
                    "expectancy_pct": m["expectancy_pct"], "pf": m["profit_factor"],
                    "win_rate": m["win_rate"], "max_dd_pct": m["max_drawdown_pct"],
                }
            )
    L.append(_md_table(pd.DataFrame(br)))
    L.append("\n## 6. Walk-forward отбор\n")
    wf_rows = []
    for method in ("gated", "ungated"):
        sub = wf_sel[wf_sel["method"] == method]
        for _, r in sub.iterrows():
            wf_rows.append(
                {
                    "method": method, "fold": int(r["fold"]),
                    "test_start": str(r["test_start_date"])[:10],
                    "selected": bool(r["selected"]),
                    "width": r.get("width_pct"), "pivot": r.get("pivot_len"),
                    "filter": r.get("filter"), "buf": r.get("buffer_pct"),
                    "tp": f"{r.get('tp_mode')}:{r.get('tp_value')}",
                    "hold": r.get("max_hold_bars"),
                    "train_n": r.get("train_num_trades"),
                    "train_exp": r.get("train_expectancy_pct"),
                    "test_n": r.get("test_num_trades"),
                    "test_net16": r.get("test_net_pnl_pct"),
                    "test_gross": r.get("test_gross_pnl_pct"),
                }
            )
    L.append(_md_table(pd.DataFrame(wf_rows)))
    pooled_rows = []
    for method in ("gated", "ungated"):
        for fee in FEES:
            m = summary["walk_forward"][method]["pooled"][f"fee_{fee}"]
            pooled_rows.append(
                {
                    "method": method, "fee_bps": fee, "trades": m["num_trades"],
                    "gross_pct": m["gross_pnl_pct"], "net_pct": m["net_pnl_pct"],
                    "expectancy_pct": m["expectancy_pct"], "pf": m["profit_factor"],
                    "win_rate": m["win_rate"], "max_dd_pct": m["max_drawdown_pct"],
                }
            )
    L.append(_md_table(pd.DataFrame(pooled_rows)))
    L.append("\n## 7. Лучшие in-sample конфигурации (диагностика, не OOS)\n")
    cols_top = [
        "width_pct", "pivot_len", "filter", "buffer_pct", "tp_mode",
        "tp_value", "max_hold_bars", "full_num_trades", "full_gross_pnl_pct",
        "full_net_pnl_pct", "full_profit_factor", "full_win_rate",
        "test_net_pnl_pct",
    ]
    L.append("Топ по full net16:\n")
    L.append(_md_table(top_net, cols_top, max_rows=10))
    L.append("\nТоп по full gross:\n")
    L.append(_md_table(top_gross, cols_top, max_rows=10))
    L.append("\n## 8. Распределение всех конфигураций на OOS\n")
    L.append(_md_table(pd.DataFrame([oos_dist]), list(oos_dist.keys())))
    L.append("\n## 9. Event study (агрегированные средние по всем толщинам/пивотам)\n")
    es = summary["event_study_weighted"]
    L.append(_md_table(pd.DataFrame(es)))
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force-events", action="store_true")
    ap.add_argument("--rebuild-bars", action="store_true")
    ap.add_argument("--skip-grid", action="store_true", help="только event study/абляции")
    args = ap.parse_args()

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.rebuild_bars or not BARS_PATH.exists():
        if not SOURCE_1S.exists():
            raise FileNotFoundError(f"Нет 1s-источника: {SOURCE_1S}")
        print("[bars] Строим 15m-бары...", flush=True)
        build_bars(SOURCE_1S, BARS_PATH, interval_min=15)
    bars = load_bars(BARS_PATH)
    print(
        f"[bars] {len(bars):,} баров: {bars['datetime'].iloc[0]} .. {bars['datetime'].iloc[-1]}",
        flush=True,
    )

    # 1) Генерация событий.
    missing = [
        (w, p, str(BARS_PATH), str(_event_path(w, p)))
        for w in WIDTHS for p in PIVOTS
        if args.force_events or not _event_path(w, p).exists()
    ]
    level_rows = []
    if missing:
        print(f"[events] Генерируем {len(missing)} таблиц событий...", flush=True)
        with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(missing)))) as ex:
            for row in ex.map(_generate_event_task, missing):
                level_rows.append(row)
                print(
                    f"  w={row['width_pct']:.3f} p={row['pivot_len']:2d}: "
                    f"levels={row['n_levels']} invalid={row['n_levels_invalidated']} "
                    f"events={row['n_events']}",
                    flush=True,
                )
        # Дополняем недостающие строки из уже существующих parquet (если force был частичным).
    # Пересоберём level_summary по всем таблицам (n_events из parquet; level stats только для
    # сгенерированных сейчас; для старых при необходимости можно перегенерировать --force-events).
    if level_rows:
        ls = pd.DataFrame(level_rows).sort_values(["width_pct", "pivot_len"])
        ls.to_csv(RESULTS_DIR / "level_summary.csv", index=False)
        print("[events] level_summary.csv сохранён", flush=True)

    # 2) Event study + признаковые абляции.
    print("[study] Event study...", flush=True)
    es_df, es_year_df = build_event_study(bars)
    es_df.to_csv(RESULTS_DIR / "event_study.csv", index=False)
    es_year_df.to_csv(RESULTS_DIR / "event_study_by_year.csv", index=False)
    # Взвешенная по N сводка по фильтрам/горизонтам (по всем толщинам/пивотам).
    agg_rows = []
    for (fname, h), g in es_df.groupby(["filter", "horizon_bars"]):
        n = int(g["n"].sum())
        wm = float((g["mean_pct"] * g["n"]).sum() / n) if n else 0.0
        wmed = float((g["median_pct"] * g["n"]).sum() / n) if n else 0.0
        agg_rows.append(
            {"filter": fname, "horizon_bars": int(h), "horizon_hours": h * 0.25,
             "n": n, "weighted_mean_pct": wm, "weighted_median_pct": wmed}
        )
    es_weighted = pd.DataFrame(agg_rows).sort_values(["filter", "horizon_bars"])

    print("[study] Абляция признаков...", flush=True)
    feat_df = build_feature_ablation(bars)
    feat_df.to_csv(RESULTS_DIR / "feature_ablation.csv", index=False)

    print("[study] Абляция инвалидации...", flush=True)
    inv_tasks = [
        (mode, 0.004, 4, str(BARS_PATH))
        for mode in ("none", "both2", "both2_whipsaw")
    ]
    with ProcessPoolExecutor(max_workers=min(3, args.workers)) as ex:
        inval_rows = list(ex.map(_invalidation_task, inv_tasks))
    inval_df = pd.DataFrame(inval_rows)
    inval_df.to_csv(RESULTS_DIR / "invalidation_ablation.csv", index=False)

    summary: dict[str, Any] = {
        "data": {
            "source_1s": str(SOURCE_1S),
            "bars_path": str(BARS_PATH),
            "symbol": "BTCUSDT",
            "timeframe": "15m",
            "n_bars": int(len(bars)),
            "start": str(bars["datetime"].iloc[0]),
            "end": str(bars["datetime"].iloc[-1]),
            "start_ts": int(bars["ts"].iloc[0]),
            "end_ts": int(bars["ts"].iloc[-1]) + BAR_MS,
        },
        "level_config_grid": {"widths_pct": list(WIDTHS), "pivots": list(PIVOTS)},
        "event_study_weighted": es_weighted.to_dict(orient="records"),
        "primary_fee_bps": PRIMARY_FEE,
        "fees_bps": list(FEES),
        "folds": make_folds(bars, TRAIN_DAYS, TEST_DAYS, N_FOLDS),
        "thresholds": {"min_train_trades": MIN_TRAIN_TRADES},
    }

    if args.skip_grid:
        (RESULTS_DIR / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default)
        )
        print(f"[done] skip-grid, {time.time()-t0:.1f}s", flush=True)
        return 0

    # 3) Сетка + walk-forward.
    print("[grid] Оценка сетки (15 event tables × 6 фильтров × 140 выходов)...", flush=True)
    grid_tasks = [
        (
            w, p, str(BARS_PATH), str(_event_path(w, p)),
            TRAIN_DAYS, TEST_DAYS, N_FOLDS,
        )
        for w in WIDTHS for p in PIVOTS
        if _event_path(w, p).exists()
    ]
    grid_parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, part in enumerate(ex.map(evaluate_event_table, grid_tasks), start=1):
            grid_parts.append(part)
            print(
                f"  grid task {idx}/{len(grid_tasks)}: {len(part)} конфигов, "
                f"{time.time()-t0:.1f}s",
                flush=True,
            )
    grid = pd.concat(grid_parts, ignore_index=True)
    grid.to_parquet(RESULTS_DIR / "grid_all_folds.parquet", index=False)
    print(f"[grid] Всего строк: {len(grid):,}", flush=True)

    grid_summary = build_grid_summary(grid, N_FOLDS)
    grid_summary.to_csv(RESULTS_DIR / "grid_summary.csv", index=False)

    width_df, filter_df, exit_df = build_group_summaries(grid_summary)
    width_df.to_csv(RESULTS_DIR / "width_summary.csv", index=False)
    filter_df.to_csv(RESULTS_DIR / "filter_summary.csv", index=False)
    exit_df.to_csv(RESULTS_DIR / "exit_summary.csv", index=False)

    top_net = grid_summary.sort_values("full_net_pnl_pct", ascending=False).head(30).reset_index(drop=True)
    top_gross = grid_summary.sort_values("full_gross_pnl_pct", ascending=False).head(30).reset_index(drop=True)
    top_net.to_csv(RESULTS_DIR / "in_sample_top_net.csv", index=False)
    top_gross.to_csv(RESULTS_DIR / "in_sample_top_gross.csv", index=False)

    # OOS-распределение по всем конфигам.
    oos_dist: dict[str, Any] = {}
    for min_trades in (0, 30, 50, 100):
        sub = grid_summary[grid_summary["test_num_trades"] >= min_trades]
        if len(sub):
            oos_dist[f"n_configs_ge{min_trades}"] = int(len(sub))
            oos_dist[f"negative_net16_ge{min_trades}"] = int((sub["test_net_pnl_pct"] < 0).sum())
            oos_dist[f"positive_net16_ge{min_trades}"] = int((sub["test_net_pnl_pct"] > 0).sum())
            oos_dist[f"positive_gross_ge{min_trades}"] = int((sub["test_gross_pnl_pct"] > 0).sum())
            oos_dist[f"median_net16_ge{min_trades}"] = float(sub["test_net_pnl_pct"].median())
            oos_dist[f"best_net16_ge{min_trades}"] = float(sub["test_net_pnl_pct"].max())
    eligible = grid_summary[grid_summary["test_num_trades"] >= 30]
    best_oos_row = None
    if len(eligible):
        best_oos_row = eligible.loc[eligible["test_net_pnl_pct"].idxmax()]
        oos_dist["best_oos_net16_config"] = {
            k: (int(best_oos_row[k]) if k in ("pivot_len", "max_hold_bars") else
                (float(best_oos_row[k]) if isinstance(best_oos_row[k], (np.floating, float)) else best_oos_row[k]))
            for k in CONFIG_COLS
        }
        oos_dist["best_oos_net16"] = float(best_oos_row["test_net_pnl_pct"])
        oos_dist["best_oos_net16_trades"] = int(best_oos_row["test_num_trades"])
    (RESULTS_DIR / "oos_distribution.json").write_text(
        json.dumps(oos_dist, indent=2, ensure_ascii=False, default=_json_default)
    )

    # 4) Walk-forward отбор.
    print("[wf] Отбор walk-forward...", flush=True)
    folds = make_folds(bars, TRAIN_DAYS, TEST_DAYS, N_FOLDS)
    wf_sel = select_walk_forward(grid, folds, MIN_TRAIN_TRADES)
    wf_sel.to_csv(RESULTS_DIR / "walk_forward_selected.csv", index=False)

    wf_summary: dict[str, Any] = {}
    for method in ("gated", "ungated"):
        rows = wf_sel[(wf_sel["method"] == method) & (wf_sel["selected"])].copy()
        trades = collect_trades_for_rows(bars, rows, PRIMARY_FEE)
        trades.to_csv(RESULTS_DIR / f"trades_walk_forward_{method}.csv", index=False)
        p0, p1 = folds[0]["test_start"], folds[-1]["test_end"]
        pooled = {}
        for fee in FEES:
            pooled[f"fee_{fee}"] = _metrics_for_fee(trades, fee, p0, p1)
        wf_summary[method] = {
            "folds_selected": int(len(rows)),
            "folds_total": int(len(folds)),
            "pooled": pooled,
        }
    summary["walk_forward"] = wf_summary

    # Oracle по фолдам (диагностика, не торгуемая стратегия).
    oracle_rows = []
    for fd in folds:
        i = fd["fold"]
        mask = grid[f"test_f{i}_num_trades"] >= 10
        if mask.any():
            sub = grid.loc[mask]
            col = f"test_f{i}_net_pnl_pct"
            idx = sub[col].idxmax()
            r = grid.loc[idx]
            rec = {k: r[k] for k in CONFIG_COLS}
            rec.update(
                {
                    "fold": int(i),
                    "test_num_trades": int(r[f"test_f{i}_num_trades"]),
                    "test_net_pnl_pct": float(r[col]),
                    "test_gross_pnl_pct": float(r[f"test_f{i}_gross_pnl_pct"]),
                    "test_expectancy_pct": float(r[f"test_f{i}_expectancy_pct"]),
                    "test_profit_factor": float(r[f"test_f{i}_profit_factor"]),
                }
            )
            oracle_rows.append(rec)
    oracle_df = pd.DataFrame(oracle_rows)
    oracle_df.to_csv(RESULTS_DIR / "oracle_fold_best.csv", index=False)
    summary["oracle_test_best_sum_net16_pct"] = (
        float(oracle_df["test_net_pnl_pct"].sum()) if len(oracle_df) else 0.0
    )

    # 5) Baseline.
    print("[baseline] Оценка baseline full/OOS...", flush=True)
    base_full_trades, base_oos_trades, baseline_info = evaluate_baseline(bars, folds)
    base_full_trades.to_csv(RESULTS_DIR / "trades_baseline_full.csv", index=False)
    base_oos_trades.to_csv(RESULTS_DIR / "trades_baseline_oos.csv", index=False)
    summary["baseline"] = baseline_info

    # 6) Финальные файлы.
    summary["grid"] = {
        "n_configs": int(len(grid_summary)),
        "n_event_sets": int(len(grid_tasks)),
        "filters": list(FILTER_NAMES),
        "buffers": sorted(grid_summary["buffer_pct"].unique().tolist()),
        "tp_specs": sorted(
            {(str(m), float(v)) for m, v in zip(grid_summary["tp_mode"], grid_summary["tp_value"])}
        ),
        "holds": sorted(grid_summary["max_hold_bars"].unique().tolist()),
        "full_best_net16": float(grid_summary["full_net_pnl_pct"].max()),
        "full_best_gross": float(grid_summary["full_gross_pnl_pct"].max()),
        "median_full_net16": float(grid_summary["full_net_pnl_pct"].median()),
    }
    summary["oos_distribution"] = oos_dist
    summary["in_sample_best_net"] = top_net.head(5).to_dict(orient="records")
    summary["in_sample_best_gross"] = top_gross.head(5).to_dict(orient="records")

    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default)
    )

    auto_md = build_auto_summary(
        summary, width_df, filter_df, feat_df, inval_df,
        top_net, top_gross, wf_sel, baseline_info, oos_dist,
    )
    (RESULTS_DIR / "auto_summary.md").write_text(auto_md)
    print(f"[done] {time.time()-t0:.1f}s; результаты в {RESULTS_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
