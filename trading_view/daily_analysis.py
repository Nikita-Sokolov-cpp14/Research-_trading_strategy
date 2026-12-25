#!/usr/bin/env python3
"""Дополнительная проверка дневного UT Bot: устойчивость, исполнение, ETH.

Запуск: python3 trading_view/daily_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading_view.utbot import (  # noqa: E402
    buy_and_hold_metrics,
    compute_utbot,
    metrics_at_fee,
    pine_atr,
    simulate_utbot,
)

TRADING_DIR = Path(__file__).resolve().parent
CACHE_DIR = TRADING_DIR / "cache"
RESULTS_DIR = TRADING_DIR / "results"
BTC_15M = CACHE_DIR / "BTCUSDT_15m.csv"
ETH_5M = ROOT / "research" / "ETHUSDT" / "out" / "indicators" / "ETHUSDT_5m.csv"
DAY_MS = 86_400_000

SENS = (0.5, 1.0, 1.5, 2.0, 3.0)
ATR_LEN = (7, 10, 14, 20, 28)
HA_OPTS = (False, True)
DIRS = ("both", "long", "short")
FEES = (0.0, 5.5, 16.0)


def resample_daily_from_index(df: pd.DataFrame, datetime_col: str = "datetime") -> pd.DataFrame:
    x = df.copy()
    x[datetime_col] = pd.to_datetime(x[datetime_col], utc=True)
    x = x.set_index(datetime_col)[["open", "high", "low", "close"]]
    agg = (
        x.resample("1D", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna(subset=["close"])
        .reset_index()
    )
    agg["ts"] = (agg["datetime"].dt.as_unit("ns").astype("int64") // 1_000_000).astype("int64")
    return agg[["ts", "datetime", "open", "high", "low", "close"]].reset_index(drop=True)


def bootstrap_sum_p(pnl: np.ndarray, n_boot: int = 20000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    p = np.asarray(pnl, dtype=np.float64)
    n = len(p)
    if n == 0:
        return {"prob_le_0": 1.0, "q05": 0.0, "q95": 0.0}
    sums = rng.choice(p, size=(n_boot, n), replace=True).sum(axis=1)
    return {
        "prob_le_0": float(np.mean(sums <= 0.0)),
        "q05": float(np.quantile(sums, 0.05)),
        "q95": float(np.quantile(sums, 0.95)),
    }


def equity_dd_pct(pnl_pct: np.ndarray) -> float:
    pnl = np.asarray(pnl_pct, dtype=np.float64)
    if len(pnl) == 0:
        return 0.0
    eq = np.cumprod(1.0 + pnl / 100.0)
    peak = np.maximum.accumulate(eq)
    return float(np.max((1.0 - eq / peak) * 100.0))


def trade_extra(trades: pd.DataFrame, fee_bps: float = 16.0) -> dict[str, float]:
    if trades is None or trades.empty:
        return {
            "top3_pnl_pct": 0.0,
            "net_pct_without_top3": 0.0,
            "equity_maxdd_pct": 0.0,
        }
    pnl = trades["gross_pnl_pct"].to_numpy(dtype=np.float64) - 2.0 * fee_bps / 100.0
    top3 = float(np.sort(pnl)[-3:].sum()) if len(pnl) >= 3 else float(pnl.sum())
    return {
        "top3_pnl_pct": top3,
        "net_pct_without_top3": float(pnl.sum() - top3),
        "equity_maxdd_pct": equity_dd_pct(pnl),
    }


def simulate_next_open(
    bars: pd.DataFrame,
    signals: dict[str, np.ndarray],
    fee_bps: float = 16.0,
    direction: str = "both",
    bar_ms: int = DAY_MS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Исполнение сигнала на открытии следующего бара (проверка задержки)."""
    n = len(bars)
    op = bars["open"].to_numpy(dtype=np.float64)
    cl = bars["close"].to_numpy(dtype=np.float64)
    ts = bars["ts"].to_numpy(dtype=np.int64)
    b = np.flatnonzero(signals["buy"])
    s = np.flatnonzero(signals["sell"])
    idx = np.concatenate([b, s])
    sd = np.concatenate([np.ones(len(b), dtype=np.int8), -np.ones(len(s), dtype=np.int8)])
    order = np.argsort(idx, kind="mergesort")
    events = [(int(i) + 1, int(side)) for i, side in zip(idx[order], sd[order]) if int(i) + 1 < n]
    rows: list[dict[str, Any]] = []

    def add_trade(entry_i: int, exit_i: int, side: int, exit_price: float | None = None) -> None:
        epx = float(op[entry_i])
        xpx = float(cl[exit_i]) if exit_price is None else float(exit_price)
        gross = side * (xpx / epx - 1.0) * 100.0
        net = gross - 2.0 * fee_bps / 100.0
        rows.append(
            {
                "entry_bar": entry_i,
                "exit_bar": exit_i,
                "entry_ts": int(ts[entry_i]) + bar_ms,
                "exit_ts": int(ts[exit_i]) + bar_ms,
                "side": side,
                "entry_price": epx,
                "exit_price": xpx,
                "hold_sec": int((exit_i - entry_i) * bar_ms // 1000),
                "hold_bars": int(exit_i - entry_i),
                "gross_pnl_pct": gross,
                "pnl_pct": net,
            }
        )

    if direction in ("long", "short"):
        want = 1 if direction == "long" else -1
        open_i: int | None = None
        for i, side in events:
            if side == want:
                if open_i is None:
                    open_i = i
            elif open_i is not None:
                add_trade(open_i, i, want, float(op[i]))
                open_i = None
        if open_i is not None:
            add_trade(open_i, n - 1, want)
    else:
        if events:
            cur_side = events[0][1]
            open_i = events[0][0]
            for i, side in events[1:]:
                if side != cur_side:
                    add_trade(open_i, i, cur_side, float(op[i]))
                    cur_side = side
                    open_i = i
            add_trade(open_i, n - 1, cur_side)

    trades = pd.DataFrame(rows)
    period_ms = float(n * bar_ms)
    m = metrics_at_fee(trades, fee_bps, period_ms, direction, n, bar_ms)
    return trades, m


def run_daily_grid(
    bars: pd.DataFrame,
    label: str,
    out_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(bars)
    bar_ms = DAY_MS
    parts = []
    atrs = {c: pine_atr(bars, c) for c in ATR_LEN}
    for c in ATR_LEN:
        for ha in HA_OPTS:
            for a in SENS:
                sig = compute_utbot(bars, a, c, ha, atr=atrs[c])
                for direction in DIRS:
                    res = simulate_utbot(bars, sig, fee_bps=16.0, direction=direction, bar_ms=bar_ms)
                    for fee in FEES:
                        m = metrics_at_fee(
                            res.trades, fee, float(n * bar_ms), direction, n, bar_ms
                        )
                        parts.append(
                            {
                                "symbol": label,
                                "sensitivity": a,
                                "atr_len": c,
                                "heikin_ashi": bool(ha),
                                "direction": direction,
                                "fee_bps": fee,
                                **m,
                            }
                        )
    grid = pd.DataFrame(parts)
    grid.to_csv(out_csv, index=False)
    # Сводка для both на fee16 и fee5.5.
    rows = []
    for fee in (0.0, 5.5, 16.0):
        g = grid[(grid["fee_bps"] == fee)]
        for direction in DIRS:
            gd = g[g["direction"] == direction]
            rows.append(
                {
                    "symbol": label,
                    "fee_bps": fee,
                    "direction": direction,
                    "configs": len(gd),
                    "positive_configs": int((gd["net_pnl_pct"] > 0).sum()),
                    "positive_rate": float((gd["net_pnl_pct"] > 0).mean()),
                    "median_net_pct": float(gd["net_pnl_pct"].median()),
                    "best_net_pct": float(gd["net_pnl_pct"].max()),
                }
            )
    return grid, pd.DataFrame(rows)


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    btc15 = pd.read_csv(BTC_15M)
    btc15["datetime"] = pd.to_datetime(btc15["datetime"], utc=True)
    btc_d = resample_daily_from_index(btc15)
    print(f"[btc daily] {len(btc_d)} баров {btc_d.datetime.iloc[0]} .. {btc_d.datetime.iloc[-1]}", flush=True)

    sig = compute_utbot(btc_d, 1.0, 10, False)
    summary: dict[str, Any] = {"btc_daily": {}, "eth_daily": {}}

    # Дефолтная конфигурация: both/long/short, разные комиссии.
    default_metrics = {}
    trades_both = None
    for direction in DIRS:
        res = simulate_utbot(btc_d, sig, fee_bps=16.0, direction=direction, bar_ms=DAY_MS)
        if direction == "both":
            trades_both = res.trades.copy()
            trades_both.to_csv(RESULTS_DIR / "utbot_btc_daily_default_trades.csv", index=False)
        default_metrics[direction] = {}
        for fee in FEES:
            default_metrics[direction][f"fee_{fee}"] = metrics_at_fee(
                res.trades, fee, float(len(btc_d) * DAY_MS), direction, len(btc_d), DAY_MS
            )
    summary["btc_daily"]["default"] = default_metrics
    summary["btc_daily"]["buy_and_hold"] = {
        f"fee_{fee}": buy_and_hold_metrics(btc_d, fee) for fee in FEES
    }

    # Сделки по годам / блокам.
    t = trades_both.copy()
    t["year"] = pd.to_datetime(t["entry_ts"], unit="ms", utc=True).dt.year
    blocks = (
        t.groupby("year")
        .agg(
            trades=("pnl_pct", "size"),
            gross_pct=("gross_pnl_pct", "sum"),
            net16_pct=("pnl_pct", "sum"),
            win_rate=("pnl_pct", lambda x: float((x > 0).mean())),
        )
        .reset_index()
    )
    blocks.to_csv(RESULTS_DIR / "utbot_btc_daily_blocks.csv", index=False)

    # Bootstrap и вклад лучших сделок.
    pnl = t["pnl_pct"].to_numpy(dtype=np.float64)
    extra = trade_extra(t, 16.0)
    summary["btc_daily"]["default"]["both"]["bootstrap_net16"] = bootstrap_sum_p(pnl)
    summary["btc_daily"]["default"]["both"]["top3_trades_pnl_pct"] = extra["top3_pnl_pct"]
    summary["btc_daily"]["default"]["both"]["net16_without_top3_pct"] = extra["net_pct_without_top3"]
    summary["btc_daily"]["default"]["both"]["equity_maxdd_pct"] = extra["equity_maxdd_pct"]
    summary["btc_daily"]["default"]["both"]["long_short_net16"] = {
        str(int(k)): float(v) for k, v in t.groupby("side")["pnl_pct"].sum().items()
    }

    # Walk-forward 1d: пул сделок выбранных gated-конфигураций (both) и их хрупкость.
    wf_sel_path = RESULTS_DIR / "utbot_walk_forward_selected.csv"
    wf_summary: dict[str, Any] = {}
    if wf_sel_path.exists():
        wf_sel = pd.read_csv(wf_sel_path)
        sel = wf_sel[
            (wf_sel["timeframe"] == "1d")
            & (wf_sel["direction"] == "both")
            & (wf_sel["method"] == "gated")
            & (wf_sel["selected"] == True)  # noqa: E712
        ]
        entry_ts = btc_d["ts"].to_numpy(dtype=np.int64) + DAY_MS
        parts = []
        sig_cache: dict[tuple[float, int, bool], dict[str, np.ndarray]] = {}
        for _, r in sel.iterrows():
            key = (float(r["sensitivity"]), int(r["atr_len"]), bool(r["heikin_ashi"]))
            if key not in sig_cache:
                sig_cache[key] = compute_utbot(btc_d, key[0], key[1], key[2])
            s0 = int(np.searchsorted(entry_ts, int(r["test_start_ts"]), side="left"))
            s1 = int(np.searchsorted(entry_ts, int(r["test_end_ts"]), side="left"))
            res = simulate_utbot(
                btc_d, sig_cache[key], fee_bps=16.0, direction="both",
                bar_ms=DAY_MS, start_idx=s0, end_idx=s1,
            )
            if not res.trades.empty:
                tr = res.trades.copy()
                tr["fold"] = int(r["fold"])
                parts.append(tr)
        if parts:
            wf_trades = pd.concat(parts, ignore_index=True)
            wf_trades.to_csv(RESULTS_DIR / "utbot_btc_daily_wf_both_gated_trades.csv", index=False)
            wf_extra = trade_extra(wf_trades, 16.0)
            p_wf = wf_trades["gross_pnl_pct"].to_numpy() - 2.0 * 16.0 / 100.0
            wf_summary = {
                "num_trades": int(len(wf_trades)),
                "net16_pct": float(p_wf.sum()),
                "gross_pct": float(wf_trades["gross_pnl_pct"].sum()),
                "top3_pnl_pct": wf_extra["top3_pnl_pct"],
                "net16_without_top3_pct": wf_extra["net_pct_without_top3"],
                "equity_maxdd_pct": wf_extra["equity_maxdd_pct"],
                "bootstrap_net16": bootstrap_sum_p(p_wf),
                "positive_folds": int(sel["test_net_pnl_pct"].gt(0).sum()),
                "folds_selected": int(len(sel)),
            }
        summary["btc_daily"]["wf_both_gated"] = wf_summary

    # Исполнение на next open.
    execution_rows = []
    for direction in ("both",):
        close_res = simulate_utbot(btc_d, sig, fee_bps=16.0, direction=direction, bar_ms=DAY_MS)
        delayed_trades, delayed_m = simulate_next_open(
            btc_d, sig, fee_bps=16.0, direction=direction, bar_ms=DAY_MS
        )
        for label, tr, m in [
            ("signal_close", close_res.trades, metrics_at_fee(close_res.trades, 16.0, float(len(btc_d) * DAY_MS), direction, len(btc_d), DAY_MS)),
            ("next_open", delayed_trades, delayed_m),
        ]:
            execution_rows.append(
                {
                    "symbol": "BTCUSDT",
                    "timeframe": "1d",
                    "direction": direction,
                    "execution": label,
                    "num_trades": m["num_trades"],
                    "gross_pnl_pct": m["gross_pnl_pct"],
                    "net16_pct": m["net_pnl_pct"],
                    "win_rate": m["win_rate"],
                    "profit_factor": m["profit_factor"],
                }
            )
    exec_df = pd.DataFrame(execution_rows)
    exec_df.to_csv(RESULTS_DIR / "utbot_btc_daily_execution.csv", index=False)

    # Чувствительность дневной сетки BTC.
    grid_btc = pd.read_csv(RESULTS_DIR / "utbot_grid.csv")
    btc_d_both = grid_btc[
        (grid_btc["timeframe"] == "1d")
        & (grid_btc["direction"] == "both")
        & (grid_btc["fee_bps"] == 16.0)
    ].copy()
    sens = (
        btc_d_both.groupby(["sensitivity", "heikin_ashi"])
        .agg(
            configs=("net_pnl_pct", "size"),
            median_net16=("net_pnl_pct", "median"),
            positive_rate=("net_pnl_pct", lambda x: float((x > 0).mean())),
            best_net16=("net_pnl_pct", "max"),
            median_trades=("num_trades", "median"),
        )
        .reset_index()
    )
    sens.to_csv(RESULTS_DIR / "utbot_btc_daily_sensitivity.csv", index=False)

    # ETHUSDT daily из существующего 5m-кэша (read-only).
    if ETH_5M.exists():
        eth5 = pd.read_csv(ETH_5M)
        eth_d = resample_daily_from_index(eth5)
        print(f"[eth daily] {len(eth_d)} баров {eth_d.datetime.iloc[0]} .. {eth_d.datetime.iloc[-1]}", flush=True)
        eth_grid, eth_sum = run_daily_grid(
            eth_d, "ETHUSDT", RESULTS_DIR / "utbot_eth_daily_grid.csv"
        )
        eth_sum.to_csv(RESULTS_DIR / "utbot_eth_daily_summary.csv", index=False)
        eth_sig = compute_utbot(eth_d, 1.0, 10, False)
        eth_def = {}
        for direction in DIRS:
            res = simulate_utbot(eth_d, eth_sig, fee_bps=16.0, direction=direction, bar_ms=DAY_MS)
            eth_def[direction] = {}
            for fee in FEES:
                eth_def[direction][f"fee_{fee}"] = metrics_at_fee(
                    res.trades, fee, float(len(eth_d) * DAY_MS), direction, len(eth_d), DAY_MS
                )
            if direction == "both":
                res.trades.to_csv(RESULTS_DIR / "utbot_eth_daily_default_trades.csv", index=False)
                p = res.trades["gross_pnl_pct"].to_numpy() - 2.0 * 16.0 / 100.0
                eth_extra = trade_extra(res.trades, 16.0)
                eth_def[direction]["bootstrap_net16"] = bootstrap_sum_p(p)
                eth_def[direction]["top3_trades_pnl_pct"] = eth_extra["top3_pnl_pct"]
                eth_def[direction]["net16_without_top3_pct"] = eth_extra["net_pct_without_top3"]
                eth_def[direction]["equity_maxdd_pct"] = eth_extra["equity_maxdd_pct"]
        summary["eth_daily"]["default"] = eth_def
        summary["eth_daily"]["buy_and_hold"] = {
            f"fee_{fee}": buy_and_hold_metrics(eth_d, fee) for fee in FEES
        }
        summary["eth_daily"]["grid_summary"] = eth_sum.to_dict(orient="records")
        summary["eth_daily"]["bars"] = int(len(eth_d))
        summary["eth_daily"]["start"] = str(eth_d["datetime"].iloc[0])
        summary["eth_daily"]["end"] = str(eth_d["datetime"].iloc[-1])

        # Walk-forward ETH daily (та же expanding-схема 210 + 7×90 дней, хвост обрезан данными).
        origin = int(eth_d["ts"].iloc[0] // DAY_MS) * DAY_MS
        entry_ts_eth = eth_d["ts"].to_numpy(dtype=np.int64) + DAY_MS
        eth_folds = []
        for i in range(7):
            ts_test = origin + (210 + i * 90) * DAY_MS
            te_test = origin + (210 + (i + 1) * 90) * DAY_MS
            if ts_test >= int(entry_ts_eth[-1]):
                break
            te_test = min(te_test, int(entry_ts_eth[-1]))
            eth_folds.append(
                {
                    "fold": i,
                    "test_start_ts": int(ts_test),
                    "test_end_ts": int(te_test),
                    "train_end_idx": int(np.searchsorted(entry_ts_eth, ts_test, side="left")),
                    "test_start_idx": int(np.searchsorted(entry_ts_eth, ts_test, side="left")),
                    "test_end_idx": int(np.searchsorted(entry_ts_eth, te_test, side="left")),
                }
            )
        eth_wf_rows = []
        atrs_eth = {c: pine_atr(eth_d, c) for c in ATR_LEN}
        for c in ATR_LEN:
            for ha in HA_OPTS:
                for a in SENS:
                    sig_e = compute_utbot(eth_d, a, c, ha, atr=atrs_eth[c])
                    for direction in DIRS:
                        for fd in eth_folds:
                            tr_res = simulate_utbot(
                                eth_d, sig_e, fee_bps=16.0, direction=direction,
                                bar_ms=DAY_MS, start_idx=0, end_idx=fd["train_end_idx"],
                            )
                            te_res = simulate_utbot(
                                eth_d, sig_e, fee_bps=16.0, direction=direction,
                                bar_ms=DAY_MS, start_idx=fd["test_start_idx"],
                                end_idx=fd["test_end_idx"],
                            )
                            eth_wf_rows.append(
                                {
                                    "symbol": "ETHUSDT",
                                    "sensitivity": a,
                                    "atr_len": c,
                                    "heikin_ashi": bool(ha),
                                    "direction": direction,
                                    "fold": fd["fold"],
                                    "train_num_trades": tr_res.metrics["num_trades"],
                                    "train_expectancy_pct": tr_res.metrics["expectancy_pct"],
                                    "train_profit_factor": tr_res.metrics["profit_factor"],
                                    "train_net_pnl_pct": tr_res.metrics["net_pnl_pct"],
                                    "test_num_trades": te_res.metrics["num_trades"],
                                    "test_gross_pnl_pct": te_res.metrics["gross_pnl_pct"],
                                    "test_net_pnl_pct": te_res.metrics["net_pnl_pct"],
                                    "test_expectancy_pct": te_res.metrics["expectancy_pct"],
                                    "test_profit_factor": te_res.metrics["profit_factor"],
                                }
                            )
        eth_wf = pd.DataFrame(eth_wf_rows)
        eth_wf_sel_rows = []
        eth_wf_summary_rows = []
        for direction in DIRS:
            for method in ("gated", "ungated"):
                sel_parts = []
                test_trade_parts = []
                for fd in eth_folds:
                    cand = eth_wf[
                        (eth_wf["direction"] == direction)
                        & (eth_wf["fold"] == fd["fold"])
                    ].copy()
                    mask = cand["train_num_trades"] >= 5
                    if method == "gated":
                        mask &= (cand["train_expectancy_pct"] > 0) & (
                            cand["train_profit_factor"] > 1.0
                        )
                    if not mask.any():
                        continue
                    r = cand.loc[mask].sort_values(
                        ["train_expectancy_pct", "train_net_pnl_pct", "train_num_trades"],
                        ascending=False,
                    ).iloc[0]
                    sel_parts.append(r.to_dict())
                    sig_sel = compute_utbot(
                        eth_d, float(r["sensitivity"]), int(r["atr_len"]), bool(r["heikin_ashi"])
                    )
                    res_sel = simulate_utbot(
                        eth_d, sig_sel, fee_bps=16.0, direction=direction,
                        bar_ms=DAY_MS, start_idx=fd["test_start_idx"],
                        end_idx=fd["test_end_idx"],
                    )
                    if not res_sel.trades.empty:
                        tr_sel = res_sel.trades.copy()
                        tr_sel["fold"] = fd["fold"]
                        test_trade_parts.append(tr_sel)
                trades_pool = (
                    pd.concat(test_trade_parts, ignore_index=True)
                    if test_trade_parts else pd.DataFrame()
                )
                for r in sel_parts:
                    eth_wf_sel_rows.append(
                        {"symbol": "ETHUSDT", "method": method, **r}
                    )
                if method == "gated" and direction == "both":
                    trades_pool.to_csv(
                        RESULTS_DIR / "utbot_eth_daily_wf_both_gated_trades.csv", index=False
                    )
                test_ms = sum(
                    (fd["test_end_idx"] - fd["test_start_idx"]) * DAY_MS
                    for fd in eth_folds
                )
                m = metrics_at_fee(
                    trades_pool, 16.0, float(test_ms), direction, len(eth_d), DAY_MS
                )
                eth_wf_summary_rows.append(
                    {
                        "symbol": "ETHUSDT",
                        "direction": direction,
                        "method": method,
                        "folds_selected": len(sel_parts),
                        "folds_total": len(eth_folds),
                        "top3_pnl_pct": trade_extra(trades_pool, 16.0)["top3_pnl_pct"],
                        "net16_without_top3_pct": trade_extra(trades_pool, 16.0)["net_pct_without_top3"],
                        **m,
                    }
                )
        pd.DataFrame(eth_wf_sel_rows).to_csv(
            RESULTS_DIR / "utbot_eth_daily_walk_forward_selected.csv", index=False
        )
        pd.DataFrame(eth_wf_summary_rows).to_csv(
            RESULTS_DIR / "utbot_eth_daily_walk_forward_summary.csv", index=False
        )
        summary["eth_daily"]["walk_forward"] = pd.DataFrame(
            eth_wf_summary_rows
        ).to_dict(orient="records")
    else:
        print("[eth] нет файла ETHUSDT_5m.csv, пропуск", flush=True)

    summary["btc_daily"]["blocks_by_year"] = blocks.to_dict(orient="records")
    summary["btc_daily"]["bars"] = int(len(btc_d))
    (RESULTS_DIR / "daily_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print("[done] daily_analysis", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
