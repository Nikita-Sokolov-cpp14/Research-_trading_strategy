#!/usr/bin/env python3
"""Эмпирическая проверка JohnScript / UT Bot (ATR trailing stop) на BTCUSDT.

Запуск из корня репозитория:
    python3 trading_view/run_utbot.py

Результаты складываются в trading_view/results/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRADING_DIR = Path(__file__).resolve().parent
CACHE_DIR = TRADING_DIR / "cache"
RESULTS_DIR = TRADING_DIR / "results"
BARS_PATH = CACHE_DIR / "BTCUSDT_15m.csv"
SOURCE_1S = Path(
    "/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv"
)

from trading_view.utbot import (  # noqa: E402
    buy_and_hold_metrics,
    compute_utbot,
    metrics_at_fee,
    pine_atr,
    simulate_utbot,
)

DAY_MS = 86_400_000
FEES = (0.0, 5.5, 16.0)
SENSITIVITIES = (0.5, 1.0, 1.5, 2.0, 3.0)
ATR_LENGTHS = (7, 10, 14, 20, 28)
HEIKIN_OPTIONS = (False, True)
DIRECTIONS = ("both", "long", "short")

TF_SPECS = [
    {"name": "15m", "rule": None, "bar_ms": 15 * 60_000, "wf_min_trades": 10},
    {"name": "30m", "rule": "30min", "bar_ms": 30 * 60_000, "wf_min_trades": 10},
    {"name": "1h", "rule": "1h", "bar_ms": 60 * 60_000, "wf_min_trades": 10},
    {"name": "4h", "rule": "4h", "bar_ms": 4 * 60 * 60_000, "wf_min_trades": 5},
    {"name": "1d", "rule": "1D", "bar_ms": 24 * 60 * 60_000, "wf_min_trades": 5},
]
WF_TIMEFRAMES = ("15m", "30m", "1h", "4h", "1d")


def ensure_bars() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if BARS_PATH.exists():
        return
    legacy = ROOT / "levels" / "cache" / "BTCUSDT_15m.csv"
    if legacy.exists():
        shutil.copy2(legacy, BARS_PATH)
        return
    from levels.build_bars import build_bars

    build_bars(SOURCE_1S, BARS_PATH, interval_min=15)


def resample_bars(bars15: pd.DataFrame, rule: str | None, bar_ms: int) -> pd.DataFrame:
    if rule is None:
        return bars15.copy()
    x = bars15.set_index("datetime")[["open", "high", "low", "close"]]
    agg = (
        x.resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna(subset=["close"])
        .reset_index()
    )
    agg["ts"] = (
        agg["datetime"].dt.as_unit("ns").astype("int64") // 1_000_000
    ).astype("int64")
    return agg[["ts", "datetime", "open", "high", "low", "close"]].reset_index(drop=True)


def build_folds(bars: pd.DataFrame, bar_ms: int) -> list[dict[str, int]]:
    origin_day = int(bars["ts"].iloc[0] // DAY_MS)
    origin = origin_day * DAY_MS
    entry_ts = bars["ts"].to_numpy(dtype=np.int64) + int(bar_ms)
    ts_end = int(entry_ts[-1])
    folds = []
    for i in range(7):
        test_start = origin + (210 + i * 90) * DAY_MS
        test_end = origin + (210 + (i + 1) * 90) * DAY_MS
        if test_start >= ts_end:
            break
        te = min(test_end, ts_end)
        folds.append(
            {
                "fold": i,
                "train_start_ts": origin,
                "train_end_ts": test_start,
                "test_start_ts": test_start,
                "test_end_ts": te,
                "train_start_idx": int(np.searchsorted(entry_ts, origin, side="left")),
                "train_end_idx": int(np.searchsorted(entry_ts, test_start, side="left")),
                "test_start_idx": int(np.searchsorted(entry_ts, test_start, side="left")),
                "test_end_idx": int(np.searchsorted(entry_ts, te, side="left")),
            }
        )
    return folds


def _metrics_row(
    tf: str,
    a: float,
    c: int,
    ha: bool,
    direction: str,
    trades: pd.DataFrame,
    fee_bps: float,
    bar_ms: int,
    n_bars: int,
) -> dict[str, Any]:
    period_ms = float(n_bars * bar_ms)
    m = metrics_at_fee(trades, fee_bps, period_ms, direction, n_bars, bar_ms)
    return {
        "timeframe": tf,
        "sensitivity": a,
        "atr_len": c,
        "heikin_ashi": bool(ha),
        "direction": direction,
        "fee_bps": fee_bps,
        **m,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    args = ap.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ensure_bars()
    bars15 = pd.read_csv(BARS_PATH)
    bars15["datetime"] = pd.to_datetime(bars15["datetime"], utc=True)
    print(f"[bars] 15m: {len(bars15):,} баров {bars15.datetime.iloc[0]} .. {bars15.datetime.iloc[-1]}", flush=True)

    grid_parts: list[pd.DataFrame] = []
    default_rows: list[dict[str, Any]] = []
    timeframe_rows: list[dict[str, Any]] = []
    wf_all_parts: list[pd.DataFrame] = []
    all_signals_cache: dict[tuple[str, float, int, bool], dict[str, np.ndarray]] = {}
    bars_cache: dict[str, pd.DataFrame] = {}
    folds_cache: dict[str, list[dict[str, int]]] = {}

    for spec in TF_SPECS:
        tf = spec["name"]
        bar_ms = int(spec["bar_ms"])
        bars = resample_bars(bars15, spec["rule"], bar_ms)
        bars_cache[tf] = bars
        n = len(bars)
        period_ms = float(n * bar_ms)
        print(f"[tf] {tf}: баров={n:,}, {bars.datetime.iloc[0]} .. {bars.datetime.iloc[-1]}", flush=True)
        bh = {fee: buy_and_hold_metrics(bars, fee) for fee in FEES}
        atr_by_c = {c: pine_atr(bars, c) for c in ATR_LENGTHS}

        for c in ATR_LENGTHS:
            atr = atr_by_c[c]
            for ha in HEIKIN_OPTIONS:
                for a in SENSITIVITIES:
                    sig = compute_utbot(bars, a, c, ha, atr=atr)
                    all_signals_cache[(tf, a, c, ha)] = sig
                    for direction in DIRECTIONS:
                        res = simulate_utbot(
                            bars, sig, fee_bps=16.0, direction=direction, bar_ms=bar_ms
                        )
                        trades = res.trades
                        for fee in FEES:
                            row = _metrics_row(tf, a, c, ha, direction, trades, fee, bar_ms, n)
                            grid_parts.append(pd.DataFrame([row]))
                            if a == 1.0 and c == 10 and ha is False:
                                default_rows.append(row)

        if tf in WF_TIMEFRAMES:
            folds = build_folds(bars, bar_ms)
            folds_cache[tf] = folds
            for c in ATR_LENGTHS:
                atr = atr_by_c[c]
                for ha in HEIKIN_OPTIONS:
                    for a in SENSITIVITIES:
                        sig = all_signals_cache[(tf, a, c, ha)]
                        for direction in DIRECTIONS:
                            for fd in folds:
                                tr_res = simulate_utbot(
                                    bars, sig, fee_bps=16.0, direction=direction,
                                    bar_ms=bar_ms,
                                    start_idx=fd["train_start_idx"], end_idx=fd["train_end_idx"],
                                )
                                te_res = simulate_utbot(
                                    bars, sig, fee_bps=16.0, direction=direction,
                                    bar_ms=bar_ms,
                                    start_idx=fd["test_start_idx"], end_idx=fd["test_end_idx"],
                                )
                                tr_m = {
                                    k: tr_res.metrics[k]
                                    for k in (
                                        "num_trades", "profit_factor", "expectancy_pct",
                                        "net_pnl_pct", "gross_pnl_pct", "win_rate",
                                        "sharpe_trades",
                                    )
                                }
                                te_period_ms = max(
                                    1, (fd["test_end_idx"] - fd["test_start_idx"]) * bar_ms
                                )
                                te_m = {}
                                for fee in FEES:
                                    mm = metrics_at_fee(
                                        te_res.trades, fee, float(te_period_ms),
                                        direction, n, bar_ms,
                                    )
                                    key = "net_pnl_pct" if fee == 16.0 else f"net_pnl_pct_{fee}"
                                    te_m[key] = mm["net_pnl_pct"]
                                    if fee == 16.0:
                                        for k in (
                                            "num_trades", "profit_factor", "expectancy_pct",
                                            "gross_pnl_pct", "win_rate", "max_drawdown_pct",
                                        ):
                                            te_m[k] = mm[k]
                                wf_all_parts.append(
                                    pd.DataFrame(
                                        [
                                            {
                                                "timeframe": tf,
                                                "sensitivity": a,
                                                "atr_len": c,
                                                "heikin_ashi": bool(ha),
                                                "direction": direction,
                                                "fold": fd["fold"],
                                                "test_start_ts": fd["test_start_ts"],
                                                "test_end_ts": fd["test_end_ts"],
                                                **{f"train_{k}": v for k, v in tr_m.items()},
                                                **{f"test_{k}": v for k, v in te_m.items()},
                                            }
                                        ]
                                    )
                                )
        print(f"  grid {tf} готов, {time.time()-t0:.1f}s", flush=True)

    grid = pd.concat(grid_parts, ignore_index=True)
    grid.to_csv(RESULTS_DIR / "utbot_grid.csv", index=False)
    default_df = pd.DataFrame(default_rows)
    default_df.to_csv(RESULTS_DIR / "utbot_default.csv", index=False)

    # Сводка по таймфреймам/направлениям на полной выборке.
    summary_rows = []
    for (tf, direction), g in grid.groupby(["timeframe", "direction"], sort=False):
        g16 = g[g["fee_bps"] == 16.0].copy()
        g0 = g[g["fee_bps"] == 0.0].copy()
        # Лучшая по net16 конфигурация с >=10 сделками.
        elig = g16[g16["num_trades"] >= 10]
        if len(elig):
            best = elig.loc[elig["net_pnl_pct"].idxmax()]
            best_cfg = {
                "sensitivity": float(best["sensitivity"]),
                "atr_len": int(best["atr_len"]),
                "heikin_ashi": bool(best["heikin_ashi"]),
            }
            best_net16 = float(best["net_pnl_pct"])
            best_n = int(best["num_trades"])
            best_gross_at_best = float(
                g0[
                    (g0["sensitivity"] == best["sensitivity"])
                    & (g0["atr_len"] == best["atr_len"])
                    & (g0["heikin_ashi"] == best["heikin_ashi"])
                ]["gross_pnl_pct"].iloc[0]
            )
            best_net55 = float(
                grid[
                    (grid["timeframe"] == tf)
                    & (grid["direction"] == direction)
                    & (grid["fee_bps"] == 5.5)
                    & (grid["sensitivity"] == best["sensitivity"])
                    & (grid["atr_len"] == best["atr_len"])
                    & (grid["heikin_ashi"] == best["heikin_ashi"])
                ]["net_pnl_pct"].iloc[0]
            )
        else:
            best_cfg, best_net16, best_n, best_gross_at_best, best_net55 = {}, 0.0, 0, 0.0, 0.0
        best_gross_row = g0.loc[g0["gross_pnl_pct"].idxmax()]
        # Buy-and-hold того же таймфрейма.
        bars = bars_cache[tf]
        bh16 = buy_and_hold_metrics(bars, 16.0)
        summary_rows.append(
            {
                "timeframe": tf,
                "direction": direction,
                "configs": int(len(g16)),
                "positive_net16_configs": int((g16["net_pnl_pct"] > 0).sum()),
                "positive_gross_configs": int((g0["gross_pnl_pct"] > 0).sum()),
                "median_net16_pct": float(g16["net_pnl_pct"].median()),
                "median_gross_pct": float(g0["gross_pnl_pct"].median()),
                "best_net16_pct": best_net16,
                "best_net5p5_pct": best_net55,
                "best_gross_pct": best_gross_at_best,
                "best_net16_trades": best_n,
                "best_net16_cfg": json.dumps(best_cfg, ensure_ascii=False),
                "best_gross_pct_any": float(best_gross_row["gross_pnl_pct"]),
                "best_gross_cfg_any": json.dumps(
                    {
                        "sensitivity": float(best_gross_row["sensitivity"]),
                        "atr_len": int(best_gross_row["atr_len"]),
                        "heikin_ashi": bool(best_gross_row["heikin_ashi"]),
                    },
                    ensure_ascii=False,
                ),
                "buyhold_gross_pct": float(bh16["gross_pnl_pct"]),
                "buyhold_net16_pct": float(bh16["net_pnl_pct"]),
                "buyhold_maxdd_pct": float(bh16["max_drawdown_pct"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS_DIR / "utbot_timeframe_summary.csv", index=False)

    # Walk-forward отбор.
    if wf_all_parts:
        wf_all = pd.concat(wf_all_parts, ignore_index=True)
        wf_all.to_csv(RESULTS_DIR / "utbot_walk_forward_all.csv", index=False)
        sel_rows = []
        for tf in WF_TIMEFRAMES:
            min_trades = dict((s["name"], s["wf_min_trades"]) for s in TF_SPECS)[tf]
            folds = folds_cache[tf]
            bars = bars_cache[tf]
            bar_ms = int(dict((s["name"], s["bar_ms"]) for s in TF_SPECS)[tf])
            n = len(bars)
            for direction in DIRECTIONS:
                sub = wf_all[
                    (wf_all["timeframe"] == tf) & (wf_all["direction"] == direction)
                ]
                for fd in folds:
                    f = fd["fold"]
                    fsub = sub[sub["fold"] == f].copy()
                    mask = fsub["train_num_trades"] >= min_trades
                    gated = mask & (fsub["train_expectancy_pct"] > 0) & (fsub["train_profit_factor"] > 1.0)
                    for method, m in (("gated", gated), ("ungated", mask)):
                        rec: dict[str, Any] = {
                            "timeframe": tf,
                            "direction": direction,
                            "method": method,
                            "fold": f,
                            "test_start_ts": int(fd["test_start_ts"]),
                            "test_end_ts": int(fd["test_end_ts"]),
                            "n_candidates": int(m.sum()),
                            "selected": False,
                        }
                        if m.any():
                            cand = fsub.loc[m]
                            idx = cand.sort_values(
                                ["train_expectancy_pct", "train_net_pnl_pct", "train_num_trades"],
                                ascending=False,
                            ).index[0]
                            r = fsub.loc[idx]
                            rec.update(
                                {
                                    "selected": True,
                                    "sensitivity": float(r["sensitivity"]),
                                    "atr_len": int(r["atr_len"]),
                                    "heikin_ashi": bool(r["heikin_ashi"]),
                                    "train_num_trades": int(r["train_num_trades"]),
                                    "train_expectancy_pct": float(r["train_expectancy_pct"]),
                                    "train_profit_factor": float(r["train_profit_factor"]),
                                    "train_net_pnl_pct": float(r["train_net_pnl_pct"]),
                                    "test_num_trades": int(r["test_num_trades"]),
                                    "test_gross_pnl_pct": float(r["test_gross_pnl_pct"]),
                                    "test_net_pnl_pct": float(r["test_net_pnl_pct"]),
                                    "test_expectancy_pct": float(r["test_expectancy_pct"]),
                                    "test_profit_factor": float(r["test_profit_factor"]),
                                    "test_win_rate": float(r["test_win_rate"]),
                                    "test_max_drawdown_pct": float(r["test_max_drawdown_pct"]),
                                }
                            )
                        else:
                            for k in (
                                "test_num_trades", "test_gross_pnl_pct", "test_net_pnl_pct",
                                "test_expectancy_pct", "test_profit_factor",
                            ):
                                rec[k] = 0.0
                        sel_rows.append(rec)
        wf_sel = pd.DataFrame(sel_rows)
        wf_sel.to_csv(RESULTS_DIR / "utbot_walk_forward_selected.csv", index=False)

        # Пул тестовых сделок по выбранным конфигурациям.
        wf_summary_rows = []
        for tf in WF_TIMEFRAMES:
            min_trades = dict((s["name"], s["wf_min_trades"]) for s in TF_SPECS)[tf]
            folds = folds_cache[tf]
            bars = bars_cache[tf]
            bar_ms = int(dict((s["name"], s["bar_ms"]) for s in TF_SPECS)[tf])
            n = len(bars)
            for direction in DIRECTIONS:
                for method in ("gated", "ungated"):
                    sel = wf_sel[
                        (wf_sel["timeframe"] == tf)
                        & (wf_sel["direction"] == direction)
                        & (wf_sel["method"] == method)
                        & (wf_sel["selected"])
                    ]
                    trade_parts = []
                    for _, r in sel.iterrows():
                        fd = next(x for x in folds if x["fold"] == int(r["fold"]))
                        sig = all_signals_cache[
                            (tf, float(r["sensitivity"]), int(r["atr_len"]), bool(r["heikin_ashi"]))
                        ]
                        res = simulate_utbot(
                            bars, sig, fee_bps=16.0, direction=direction,
                            bar_ms=bar_ms,
                            start_idx=fd["test_start_idx"], end_idx=fd["test_end_idx"],
                        )
                        if not res.trades.empty:
                            tr = res.trades.copy()
                            tr["fold"] = int(r["fold"])
                            trade_parts.append(tr)
                    trades = pd.concat(trade_parts, ignore_index=True) if trade_parts else pd.DataFrame()
                    if tf == "15m":
                        trades.to_csv(
                            RESULTS_DIR / f"utbot_wf_trades_{direction}_{method}_15m.csv",
                            index=False,
                        )
                    # Длительность OOS = сумма test-окон.
                    test_ms = sum(
                        (fd["test_end_idx"] - fd["test_start_idx"]) * bar_ms for fd in folds
                    )
                    for fee in FEES:
                        m = metrics_at_fee(
                            trades, fee, float(test_ms), direction, n, bar_ms
                        )
                        wf_summary_rows.append(
                            {
                                "timeframe": tf,
                                "direction": direction,
                                "method": method,
                                "fee_bps": fee,
                                "folds_total": len(folds),
                                "folds_selected": int(len(sel)),
                                **m,
                            }
                        )
        wf_summary = pd.DataFrame(wf_summary_rows)
        wf_summary.to_csv(RESULTS_DIR / "utbot_walk_forward_summary.csv", index=False)

    meta = {
        "bars_15m_path": str(BARS_PATH),
        "bars_15m_count": int(len(bars15)),
        "start": str(bars15["datetime"].iloc[0]),
        "end": str(bars15["datetime"].iloc[-1]),
        "grid": {
            "sensitivities": list(SENSITIVITIES),
            "atr_lengths": list(ATR_LENGTHS),
            "heikin_ashi": list(HEIKIN_OPTIONS),
            "directions": list(DIRECTIONS),
            "fees_bps": list(FEES),
            "timeframes": [s["name"] for s in TF_SPECS],
        },
        "note": "Commissions per side; fill at close of signal bar; stop-and-reverse/no TP-SL corresponds to alerts.",
    }
    (RESULTS_DIR / "utbot_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    print("[done] результаты в", RESULTS_DIR, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
