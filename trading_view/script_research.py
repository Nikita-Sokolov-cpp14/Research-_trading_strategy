#!/usr/bin/env python3
"""Проверка скриптов из trading_view/scripts на BTCUSDT.

Часть A: standalone trend/breakout системы (Supertrend, Chandelier Exit,
Turtle Channels) по 15m/1h/4h/1d, комиссия 16 bps/сторона.
Часть B: overlays-фильтры из скриптов 3/4/6/8 + Supertrend/Chandelier/UT Bot/
Donchian поверх PFD (15m, S1-подобный momentum short и both).

Результаты: trading_view/results/scripts_*.csv/json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from levels.backtest import compute_trade_metrics  # noqa: E402
from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    compute_pfd_components,
    compute_signals_from_components,
)
from trading_view.run_utbot import resample_bars  # noqa: E402
from trading_view.script_components import (  # noqa: E402
    adx_dmi,
    chandelier_exit,
    choppiness_index,
    donchian_state,
    ema_filter_state,
    macd_state,
    rsi_conditions,
    supertrend,
    trend_indicator_a,
    zlsma,
)
from trading_view.utbot import (  # noqa: E402
    compute_utbot,
    metrics_at_fee,
    simulate_utbot,
)

TRADING = Path(__file__).resolve().parent
RESULTS = TRADING / "results"
BARS15 = TRADING / "cache" / "BTCUSDT_15m.csv"
DAY_MS = 86_400_000
BAR15_MS = 15 * 60_000
FEE = 16.0

TFS = [
    ("15m", None, BAR15_MS),
    ("1h", "1h", 60 * 60_000),
    ("4h", "4h", 4 * 60 * 60_000),
    ("1d", "1D", DAY_MS),
]


# --------------------------------------------------------------------------
# Часть A: standalone trend / breakout
# --------------------------------------------------------------------------
def simulate_turtle_channels(
    bars: pd.DataFrame,
    entry_len: int = 20,
    exit_len: int = 10,
    direction: str = "both",
    fee_bps: float = FEE,
    bar_ms: int = BAR15_MS,
) -> pd.DataFrame:
    """Упрощённая реплика Turtle Trade Channels: пробой 20, выход по 10."""
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    ts = bars["ts"].to_numpy(dtype=np.int64)
    n = len(bars)
    up = pd.Series(high).rolling(entry_len, min_periods=entry_len).max().to_numpy()
    lo = pd.Series(low).rolling(entry_len, min_periods=entry_len).min().to_numpy()
    up_exit = pd.Series(high).rolling(exit_len, min_periods=exit_len).max().to_numpy()
    lo_exit = pd.Series(low).rolling(exit_len, min_periods=exit_len).min().to_numpy()
    rows = []
    pos = 0
    entry_i = -1
    entry_px = 0.0

    def close_pos(exit_i: int) -> None:
        nonlocal pos, entry_i
        if pos == 0:
            return
        epx = close[entry_i]
        xpx = close[exit_i]
        gross = pos * (xpx / epx - 1.0) * 100.0
        net = gross - 2.0 * fee_bps / 100.0
        rows.append(
            {
                "entry_bar": int(entry_i),
                "exit_bar": int(exit_i),
                "entry_ts": int(ts[entry_i]) + bar_ms,
                "exit_ts": int(ts[exit_i]) + bar_ms,
                "side": int(pos),
                "entry_price": float(epx),
                "exit_price": float(xpx),
                "hold_sec": int((exit_i - entry_i) * bar_ms // 1000),
                "hold_bars": int(exit_i - entry_i),
                "gross_pnl_pct": float(gross),
                "pnl_pct": float(net),
            }
        )
        pos = 0
        entry_i = -1

    for i in range(n):
        if i < max(entry_len, exit_len) + 1:
            continue
        if pos == 0:
            if direction in ("both", "long") and high[i] >= up[i - 1]:
                pos = 1
                entry_i = i
            elif direction in ("both", "short") and low[i] <= lo[i - 1]:
                pos = -1
                entry_i = i
        elif pos == 1:
            if low[i] <= lo_exit[i - 1]:
                close_pos(i)
        elif pos == -1:
            if high[i] >= up_exit[i - 1]:
                close_pos(i)
    if pos != 0:
        close_pos(n - 1)
    return pd.DataFrame(rows)


def _standalone_row(
    tf: str,
    script: str,
    params: dict[str, Any],
    direction: str,
    trades: pd.DataFrame,
    bar_ms: int,
    n_bars: int,
) -> dict[str, Any]:
    period_ms = float(n_bars * bar_ms)
    m = metrics_at_fee(trades, FEE, period_ms, direction, n_bars, bar_ms)
    gross = float(trades["gross_pnl_pct"].sum()) if not trades.empty else 0.0
    n = int(len(trades))
    return {
        "timeframe": tf,
        "script": script,
        "params": json.dumps(params, ensure_ascii=False, sort_keys=True),
        "direction": direction,
        "num_trades": n,
        "win_rate": m["win_rate"],
        "profit_factor": m["profit_factor"],
        "gross_pnl_pct": gross,
        "net16_pnl_pct": m["net_pnl_pct"],
        "net5p5_pnl_pct": gross - n * 2 * 5.5 / 100.0,
        "expectancy_pct": m["expectancy_pct"],
        "max_drawdown_pct": m["max_drawdown_pct"],
        "compounded_net_pct": m["compounded_net_pct"],
    }


def run_standalone(bars15: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    bars_by_tf: dict[str, pd.DataFrame] = {}
    for tf, rule, bar_ms in TFS:
        bars = resample_bars(bars15, rule, bar_ms)
        bars_by_tf[tf] = bars
        print(f"[standalone] {tf}: {len(bars):,} bars", flush=True)
        # Supertrend
        for period in (7, 10, 14, 20, 28):
            for mult in (1.5, 2.0, 2.5, 3.0):
                st = supertrend(bars, period=period, multiplier=mult, change_atr=True)
                for direction in ("both", "long", "short"):
                    res = simulate_utbot(
                        bars, st, fee_bps=FEE, direction=direction, bar_ms=bar_ms
                    )
                    rows.append(
                        _standalone_row(
                            tf, "supertrend", {"period": period, "multiplier": mult},
                            direction, res.trades, bar_ms, len(bars),
                        )
                    )
        # Chandelier Exit
        for length in (14, 22, 28):
            for mult in (2.0, 3.0, 4.0):
                for use_close in (True, False):
                    ce = chandelier_exit(
                        bars, length=length, mult=mult, use_close=use_close
                    )
                    for direction in ("both", "long", "short"):
                        res = simulate_utbot(
                            bars, ce, fee_bps=FEE, direction=direction, bar_ms=bar_ms
                        )
                        rows.append(
                            _standalone_row(
                                tf, "chandelier_exit",
                                {"length": length, "mult": mult, "use_close": use_close},
                                direction, res.trades, bar_ms, len(bars),
                            )
                        )
        # Turtle channels
        for entry_len, exit_len in ((10, 5), (20, 10), (55, 20)):
            for direction in ("both", "long", "short"):
                tr = simulate_turtle_channels(
                    bars, entry_len=entry_len, exit_len=exit_len,
                    direction=direction, fee_bps=FEE, bar_ms=bar_ms,
                )
                rows.append(
                    _standalone_row(
                        tf, "turtle_channels",
                        {"entry_len": entry_len, "exit_len": exit_len},
                        direction, tr, bar_ms, len(bars),
                    )
                )
    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS / "scripts_standalone_grid.csv", index=False)

    # Сводка по (tf, script, direction): default и лучший; default params:
    defaults = {
        "supertrend": {"multiplier": 3.0, "period": 10},
        "chandelier_exit": {"length": 22, "mult": 3.0, "use_close": True},
        "turtle_channels": {"entry_len": 20, "exit_len": 10},
    }
    summary_rows = []
    for (tf, script, direction), g in grid.groupby(
        ["timeframe", "script", "direction"], sort=False
    ):
        default_key = json.dumps(defaults[script], ensure_ascii=False, sort_keys=True)
        dg = g[g["params"] == default_key]
        best = g.loc[g["net16_pnl_pct"].idxmax()]
        summary_rows.append(
            {
                "timeframe": tf,
                "script": script,
                "direction": direction,
                "configs": len(g),
                "positive_net16_configs": int((g["net16_pnl_pct"] > 0).sum()),
                "positive_gross_configs": int((g["gross_pnl_pct"] > 0).sum()),
                "median_net16_pct": float(g["net16_pnl_pct"].median()),
                "best_net16_pct": float(best["net16_pnl_pct"]),
                "best_net16_trades": int(best["num_trades"]),
                "best_net16_params": best["params"],
                "best_net5p5_pct": float(best["net5p5_pnl_pct"]),
                "best_gross_pct": float(g["gross_pnl_pct"].max()),
                "default_trades": int(dg["num_trades"].iloc[0]) if len(dg) else 0,
                "default_gross_pct": float(dg["gross_pnl_pct"].iloc[0]) if len(dg) else 0.0,
                "default_net16_pct": float(dg["net16_pnl_pct"].iloc[0]) if len(dg) else 0.0,
                "default_net5p5_pct": float(dg["net5p5_pnl_pct"].iloc[0]) if len(dg) else 0.0,
                "default_pf": float(dg["profit_factor"].iloc[0]) if len(dg) else 0.0,
            }
        )
    # Добавляем reference UT Bot (my_script) из уже посчитанной сетки.
    ut = pd.read_csv(RESULTS / "utbot_grid.csv")
    for tf in ("15m", "1h", "4h", "1d"):
        for direction in ("both", "long", "short"):
            g = ut[
                (ut["timeframe"] == tf)
                & (ut["direction"] == direction)
                & (ut["fee_bps"] == 16.0)
            ].copy()
            if g.empty:
                continue
            dg = ut[
                (ut["timeframe"] == tf)
                & (ut["direction"] == direction)
                & (ut["fee_bps"] == 16.0)
                & (ut["sensitivity"] == 1.0)
                & (ut["atr_len"] == 10)
                & (~ut["heikin_ashi"])
            ]
            best = g.loc[g["net_pnl_pct"].idxmax()]
            summary_rows.append(
                {
                    "timeframe": tf,
                    "script": "utbot (my_script)",
                    "direction": direction,
                    "configs": len(g),
                    "positive_net16_configs": int((g["net_pnl_pct"] > 0).sum()),
                    "positive_gross_configs": int((g["gross_pnl_pct"] > 0).sum()),
                    "median_net16_pct": float(g["net_pnl_pct"].median()),
                    "best_net16_pct": float(best["net_pnl_pct"]),
                    "best_net16_trades": int(best["num_trades"]),
                    "best_net16_params": json.dumps(
                        {
                            "sensitivity": float(best["sensitivity"]),
                            "atr_len": int(best["atr_len"]),
                            "heikin_ashi": bool(best["heikin_ashi"]),
                        },
                        ensure_ascii=False, sort_keys=True,
                    ),
                    "best_net5p5_pct": float(best["net_pnl_pct"]) + int(best["num_trades"]) * 0.21,
                    "best_gross_pct": float(g["gross_pnl_pct"].max()),
                    "default_trades": int(dg["num_trades"].iloc[0]) if len(dg) else 0,
                    "default_gross_pct": float(dg["gross_pnl_pct"].iloc[0]) if len(dg) else 0.0,
                    "default_net16_pct": float(dg["net_pnl_pct"].iloc[0]) if len(dg) else 0.0,
                    "default_net5p5_pct": float(dg["net_pnl_pct"].iloc[0]) + int(dg["num_trades"].iloc[0]) * 0.21 if len(dg) else 0.0,
                    "default_pf": float(dg["profit_factor"].iloc[0]) if len(dg) else 0.0,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "scripts_standalone_summary.csv", index=False)
    return grid, summary


# --------------------------------------------------------------------------
# Часть B: PFD + фильтры из скриптов
# --------------------------------------------------------------------------
def _state_from_flips(buy: np.ndarray, sell: np.ndarray) -> np.ndarray:
    n = len(buy)
    out = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(n):
        if buy[i]:
            cur = 1
        elif sell[i]:
            cur = -1
        out[i] = cur
    return out


def run_pfd_overlays(bars: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    bars = bars.copy()
    flow = np.divide(
        bars["buy_vol"].to_numpy(dtype=float) - bars["sell_vol"].to_numpy(dtype=float),
        bars["vol"].to_numpy(dtype=float),
        out=np.zeros(len(bars), dtype=float),
        where=bars["vol"].to_numpy(dtype=float) > 0,
    )
    dint = pd.DataFrame(
        {
            "ts_interval": bars["ts"].to_numpy(dtype=np.int64),
            "close_last": bars["close"].to_numpy(dtype=np.float64),
            "vwap_last": bars["vwap"].to_numpy(dtype=np.float64),
            "flow": flow,
        }
    )
    W = 60
    comp = compute_pfd_components(dint, W, "vwap", max_gap_sec=3600)

    close = bars["close"].to_numpy(dtype=np.float64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    ts_close = bars["ts"].to_numpy(dtype=np.int64) + BAR15_MS - 1000
    arrays_1s = {"ts": ts_close, "high": high, "low": low, "close": close}

    # Фильтры-состояния на 15m (сигнал PFD тоже на закрытии 15m бара).
    ema200 = ema_filter_state(bars, 200)
    ema50 = ema_filter_state(bars, 50)
    rsi = rsi_conditions(bars, length=14, ma_length=14)
    adx_s = adx_dmi(bars, di_len=10, adx_len=5)
    adx14 = adx_dmi(bars, di_len=14, adx_len=14)
    ci = choppiness_index(bars, length=14)
    st = supertrend(bars, period=10, multiplier=3.0)
    ce = chandelier_exit(bars, length=22, mult=3.0, use_close=True)
    ub = compute_utbot(bars, 1.0, 10, False)
    ub_state = _state_from_flips(ub["buy"], ub["sell"])
    t_state = _state_from_flips(ub["buy"], ub["sell"])  # same state; flips only
    # Donchian state из 7.txt
    dstate = donchian_state(bars, entry_len=20, exit_len=10)["state"]
    zl = zlsma(bars, 32)
    zl_prev = np.r_[np.nan, zl[:-1]]
    ta = trend_indicator_a(bars, 9)
    macd = macd_state(bars, 12, 26, 9)

    valid_ema = np.isfinite(ema200["ema"])
    ema_aligned_long = valid_ema & ema200["long"]
    ema_aligned_short = valid_ema & ema200["short"]
    ema_above_long = ema_aligned_short  # против тренда (как C1)
    ema_above_short = ema_aligned_long
    ema_cross_long = ema50["ema"] > ema200["ema"]
    ema_cross_short = ema50["ema"] < ema200["ema"]

    valid_rsi = np.isfinite(rsi["rsi"])
    rsi_lvl_long = valid_rsi & rsi["level_long"]
    rsi_lvl_short = valid_rsi & rsi["level_short"]
    rsi_ma_long = valid_rsi & np.isfinite(rsi["rsi_ma"]) & rsi["ma_cross_long"]
    rsi_ma_short = valid_rsi & np.isfinite(rsi["rsi_ma"]) & rsi["ma_cross_short"]
    rsi_exit_long = rsi["exit_os_long"]
    rsi_exit_short = rsi["exit_ob_short"]

    adx_long = np.isfinite(adx_s["adx"]) & (adx_s["adx"] >= 20) & (adx_s["plus"] > adx_s["minus"])
    adx_short = np.isfinite(adx_s["adx"]) & (adx_s["adx"] >= 20) & (adx_s["minus"] > adx_s["plus"])
    adx14_long = np.isfinite(adx14["adx"]) & (adx14["adx"] >= 20) & (adx14["plus"] > adx14["minus"])
    adx14_short = np.isfinite(adx14["adx"]) & (adx14["adx"] >= 20) & (adx14["minus"] > adx14["plus"])
    chop = np.isfinite(ci) & (ci < 61.8)

    st_long = st["dir"] == 1
    st_short = st["dir"] == -1
    ce_long = ce["dir"] == 1
    ce_short = ce["dir"] == -1
    ub_long = ub_state == 1
    ub_short = ub_state == -1
    don_long = dstate == 1
    don_short = dstate == -1
    zl_long = np.isfinite(zl) & (close > zl) & (zl >= zl_prev)
    zl_short = np.isfinite(zl) & (close < zl) & (zl <= zl_prev)
    zl_price_long = np.isfinite(zl) & (close > zl)
    zl_price_short = np.isfinite(zl) & (close < zl)
    ta_long = np.isfinite(ta["trend"]) & ta["long"]
    ta_short = np.isfinite(ta["trend"]) & ta["short"]
    macd_long = macd["long"]
    macd_short = macd["short"]

    filters: dict[str, dict[str, Any]] = {
        "none": {"long": np.ones(len(bars), bool), "short": np.ones(len(bars), bool),
                 "desc": "без фильтра (baseline)"},
        "ema200_aligned": {"long": ema_aligned_long, "short": ema_aligned_short,
                           "desc": "3.txt EMA Filter 200: long close>EMA, short close<EMA"},
        "ema200_against": {"long": ema_above_long, "short": ema_above_short,
                           "desc": "против EMA200 (long ниже, short выше; как C1 against)"},
        "ema50_200_cross": {"long": ema_cross_long, "short": ema_cross_short,
                            "desc": "3.txt 2 EMA Cross 50/200"},
        "rsi14_level50": {"long": rsi_lvl_long, "short": rsi_lvl_short,
                          "desc": "3.txt RSI Level 50 (long RSI>50, short RSI<50)"},
        "rsi14_ma_cross": {"long": rsi_ma_long, "short": rsi_ma_short,
                           "desc": "3.txt RSI MA Cross (RSI14 vs SMA14)"},
        "rsi14_exit_os_ob": {"long": rsi_exit_long, "short": rsi_exit_short,
                             "desc": "3.txt RSI Exits OB/OS zones (20/80)"},
        "adx_script_10_5": {"long": adx_long, "short": adx_short,
                            "desc": "3.txt DMI(adx=5,di=10,key=20): ADX>=20 + DI direction"},
        "adx14_standard": {"long": adx14_long, "short": adx14_short,
                           "desc": "DMI ADX14/DI14 >=20 + DI direction"},
        "choppiness_lt61_8": {"long": chop, "short": chop,
                              "desc": "3.txt Choppiness Index(14) < 61.8 (trending)"},
        "adx_script_&_chop": {"long": adx_long & chop, "short": adx_short & chop,
                              "desc": "ADX script + Choppiness < 61.8"},
        "supertrend_aligned": {"long": st_long, "short": st_short,
                               "desc": "5.txt Supertrend(10,3) направление"},
        "chandelier_aligned": {"long": ce_long, "short": ce_short,
                               "desc": "Chandelier Exit(22,3) направление"},
        "utbot_aligned": {"long": ub_long, "short": ub_short,
                          "desc": "my_script UT Bot (a=1,c=10) направление"},
        "donchian_state_aligned": {"long": don_long, "short": don_short,
                                   "desc": "7.txt Turtle/Donchian(20) состояние пробоя"},
        "zlsma_price_slope": {"long": zl_long, "short": zl_short,
                              "desc": "8.txt ZLSMA(32): цена по сторону + наклон в ту же сторону"},
        "zlsma_price_only": {"long": zl_price_long, "short": zl_price_short,
                             "desc": "ZLSMA(32): только цена выше/ниже линии"},
        "trend_indicator_a": {"long": ta_long, "short": ta_short,
                              "desc": "6.txt Trend Indicator A (HA MA9): знак trend"},
        "macd_aligned": {"long": macd_long, "short": macd_short,
                         "desc": "4.txt MACD(12,26,9) >/< signal"},
        "ema200_&_rsi50": {
            "long": ema_aligned_long & rsi_lvl_long,
            "short": ema_aligned_short & rsi_lvl_short,
            "desc": "комбо: EMA200 aligned + RSI14 level 50",
        },
    }

    baseline_configs = [
        ("s1_analog_short", "short"),
        ("pfd_both", "both"),
    ]
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "bars": int(len(bars)),
        "period": f"{bars['datetime'].iloc[0]} .. {bars['datetime'].iloc[-1]}",
        "pfd_window": W,
        "pfd_sigma": 2.0,
        "pfd_confirm_intervals": 1,
        "pfd_price_source": "vwap",
        "take_profit": 0.03,
        "stop_loss": 0.0075,
        "max_hold_sec": 172800,
        "fee_bps": FEE,
    }

    for base_name, pfd_direction in baseline_configs:
        sig_base = compute_signals_from_components(
            dint, comp, 2.0, "momentum", 1,
            direction=pfd_direction, pz_weight=1.0, intz_weight=1.0,
        )
        base_nsig = int((sig_base != 0).sum())
        for fname, fdef in filters.items():
            if fname == "none":
                keep = np.ones(len(bars), dtype=bool)
            else:
                keep = np.where(sig_base > 0, fdef["long"], np.where(sig_base < 0, fdef["short"], True))
            sig = np.where(keep, sig_base, 0).astype(np.int8)
            res = run_backtest(
                ts_close, sig, close, arrays_1s,
                0.03, 0.0075, 172800, FEE, True, max_gap_sec=3600,
            )
            tr = res.to_frame()
            if not tr.empty:
                tr["gross_pnl_pct"] = (
                    tr["side"] * (tr["exit_price"] / tr["entry_price"] - 1.0) * 100.0
                )
            m = compute_trade_metrics(
                tr,
                period_start_ts=int(ts_close[0]),
                period_end_ts=int(ts_close[-1]),
                fee_bps=FEE,
            )
            gross = float(m["gross_pnl_pct"])
            n = int(m["num_trades"])
            rows.append(
                {
                    "baseline": base_name,
                    "pfd_direction": pfd_direction,
                    "filter": fname,
                    "description": fdef["desc"],
                    "n_signals_raw": base_nsig,
                    "n_trades": n,
                    "win_rate": m["win_rate"],
                    "profit_factor": m["profit_factor"],
                    "gross_pnl_pct": gross,
                    "net16_pnl_pct": m["net_pnl_pct"],
                    "net5p5_pnl_pct": gross - n * 2 * 5.5 / 100.0,
                    "expectancy_net16_pct": m["expectancy_pct"],
                    "max_drawdown_pct": m["max_drawdown_pct"],
                    "avg_hold_sec": m["avg_hold_sec"],
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "scripts_pfd_filter_overlay.csv", index=False)
    return out, meta


def main() -> int:
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    bars15 = pd.read_csv(BARS15)
    bars15["datetime"] = pd.to_datetime(bars15["datetime"], utc=True)
    print(f"[bars] 15m: {len(bars15)} {bars15.datetime.iloc[0]} .. {bars15.datetime.iloc[-1]}", flush=True)

    print("[A] standalone trend/breakout...", flush=True)
    grid, summary = run_standalone(bars15)
    print(f"  done {len(grid)} rows, {time.time()-t0:.1f}s", flush=True)

    print("[B] PFD + script filters...", flush=True)
    overlay, meta = run_pfd_overlays(bars15)
    print(f"  done {len(overlay)} rows, {time.time()-t0:.1f}s", flush=True)

    (RESULTS / "scripts_research_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )
    print(f"[done] {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
