#!/usr/bin/env python3
"""Python-реплика ядра JohnScript (TradingView Pine v5) и бэктест.

Ядро скрипта — ATR trailing stop из семейства UT Bot Alerts:
  nLoss = sensitivity * ATR(atr_len, RMA/Wilder)
  stop[t] = ratchet от close (или Heikin Ashi close),
  buy  = close пересекает stop снизу вверх,
  sell = close пересекает stop сверху вниз.

Остальные элементы исходного скрипта (EMA50, Bollinger, LinReg-свечи,
сигнальная MA) не участвуют в сигналах и здесь не влияют на сделки.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(close)
    if n == 0:
        return np.array([], dtype=np.float64)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    if n > 1:
        prev_close = close[:-1]
        tr[1:] = np.maximum.reduce(
            [
                high[1:] - low[1:],
                np.abs(high[1:] - prev_close),
                np.abs(low[1:] - prev_close),
            ]
        )
    return tr


def wilder_rma(values: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.rma: SMA-затравка на первых length значениях, затем alpha=1/length."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if length < 1 or n < length:
        return out
    seed = float(np.mean(arr[:length]))
    out[length - 1] = seed
    alpha = 1.0 / float(length)
    for i in range(length, n):
        out[i] = out[i - 1] + alpha * (arr[i] - out[i - 1])
    return out


def pine_atr(bars: pd.DataFrame, length: int) -> np.ndarray:
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    close = bars["close"].to_numpy(dtype=np.float64)
    return wilder_rma(true_range(high, low, close), int(length))


def compute_utbot(
    bars: pd.DataFrame,
    sensitivity: float = 1.0,
    atr_len: int = 10,
    heikin_ashi: bool = False,
    atr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Возвращает stop, buy, sell и source — каузально, по закрытым барам."""
    close = bars["close"].to_numpy(dtype=np.float64)
    if heikin_ashi:
        op = bars["open"].to_numpy(dtype=np.float64)
        hi = bars["high"].to_numpy(dtype=np.float64)
        lo = bars["low"].to_numpy(dtype=np.float64)
        src = (op + hi + lo + close) / 4.0
    else:
        src = close
    n = len(src)
    if atr is None:
        atr = pine_atr(bars, int(atr_len))
    nloss = float(sensitivity) * atr
    stop = np.full(n, np.nan, dtype=np.float64)
    buy = np.zeros(n, dtype=bool)
    sell = np.zeros(n, dtype=bool)
    if n == 0:
        return {"src": src, "atr": atr, "stop": stop, "buy": buy, "sell": sell}

    start = int(np.argmax(np.isfinite(atr))) if np.isfinite(atr).any() else -1
    if start < 0:
        return {"src": src, "atr": atr, "stop": stop, "buy": buy, "sell": sell}

    # Инициализация истории Pine: до start stop=na (nz -> 0).
    prev_stop = 0.0
    for i in range(start, n):
        s = float(src[i])
        nl = float(nloss[i])
        prev_src = float(src[i - 1]) if i > 0 else np.nan
        if i == start:
            # В Pine на первом валидном ATR: nz(stop[1],0)=0, src>0,
            # ветка max(0, src-nLoss) даёт тот же результат, что src-nLoss.
            cur = s - nl if s > prev_stop else s + nl
        else:
            if s > prev_stop and np.isfinite(prev_src) and prev_src > prev_stop:
                cur = max(prev_stop, s - nl)
            elif s < prev_stop and np.isfinite(prev_src) and prev_src < prev_stop:
                cur = min(prev_stop, s + nl)
            else:
                cur = s - nl if s > prev_stop else s + nl
        stop[i] = cur
        if i > start and np.isfinite(stop[i - 1]):
            prev_s = float(src[i - 1])
            prev_st = float(stop[i - 1])
            prev_src_ok = np.isfinite(src[i - 1])
            if prev_src_ok:
                buy[i] = (s > cur) and (prev_s <= prev_st)
                sell[i] = (cur > s) and (prev_st <= prev_s)
        prev_stop = cur
    return {"src": src, "atr": atr, "stop": stop, "buy": buy, "sell": sell}


@dataclass
class TradeResult:
    trades: pd.DataFrame
    metrics: dict[str, Any]


def _metrics_from_trades(
    trades: pd.DataFrame,
    fee_bps: float,
    period_ms: float,
    mode: str,
    n_bars: int,
    bar_ms: int,
) -> dict[str, Any]:
    empty = {
        "mode": mode,
        "num_trades": 0,
        "long_trades": 0,
        "short_trades": 0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "gross_pnl_pct": 0.0,
        "net_pnl_pct": 0.0,
        "expectancy_pct": 0.0,
        "compounded_net_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "sharpe_trades": 0.0,
        "avg_hold_sec": 0.0,
        "trades_per_month": 0.0,
        "fee_bps": float(fee_bps),
        "exposure_pct": 0.0,
    }
    if trades is None or trades.empty:
        return empty
    gross = trades["gross_pnl_pct"].to_numpy(dtype=np.float64)
    pnl = gross - 2.0 * float(fee_bps) / 100.0
    n = len(pnl)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gp = float(wins.sum())
    gl = -float(losses.sum())
    pf = (999.0 if gp > 0 else 0.0) if gl <= 1e-12 else float(gp / gl)
    std = float(np.std(pnl, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(pnl) / std * np.sqrt(n)) if std > 1e-12 else 0.0
    eq = np.concatenate(([0.0], np.cumsum(pnl)))
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max(peak - eq))
    comp = float((np.prod(1.0 + pnl / 100.0) - 1.0) * 100.0)
    period_days = period_ms / 86_400_000.0
    tpm = n / (period_days / 30.4375) if period_days > 0 else 0.0
    hold = trades["hold_sec"].to_numpy(dtype=np.float64)
    exposure = float(hold.sum() / (period_ms / 1000.0) * 100.0) if period_ms > 0 else 0.0
    sides = trades["side"].to_numpy()
    return {
        "mode": mode,
        "num_trades": int(n),
        "long_trades": int((sides == 1).sum()),
        "short_trades": int((sides == -1).sum()),
        "win_rate": float(len(wins) / n),
        "profit_factor": pf,
        "gross_pnl_pct": float(gross.sum()),
        "net_pnl_pct": float(pnl.sum()),
        "expectancy_pct": float(pnl.mean()),
        "compounded_net_pct": comp,
        "max_drawdown_pct": mdd,
        "sharpe_trades": sharpe,
        "avg_hold_sec": float(hold.mean()),
        "trades_per_month": float(tpm),
        "fee_bps": float(fee_bps),
        "exposure_pct": min(exposure, 100.0),
    }


def metrics_at_fee(
    trades: pd.DataFrame,
    fee_bps: float,
    period_ms: float,
    mode: str,
    n_bars: int,
    bar_ms: int,
) -> dict[str, Any]:
    return _metrics_from_trades(trades, fee_bps, period_ms, mode, n_bars, bar_ms)


def simulate_utbot(
    bars: pd.DataFrame,
    signals: dict[str, np.ndarray],
    fee_bps: float = 16.0,
    direction: str = "both",
    bar_ms: int = 15 * 60 * 1000,
    start_idx: int | None = None,
    end_idx: int | None = None,
) -> TradeResult:
    """Бэктест по закрытиям: вход на close сигнального бара, выход на флипе.

    direction:
      - both  : stop-and-reverse, всегда в позиции после первого сигнала;
      - long  : только long-отрезки (buy -> sell), вне рынка в downtrend;
      - short : только short-отрезки (sell -> buy).
    В окне [start_idx, end_idx) позиция стартует с нуля; открытая в конце
    закрывается по close последнего бара окна.
    """
    if direction not in ("both", "long", "short"):
        raise ValueError("direction: both | long | short")
    n = len(bars)
    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = n
    start_idx = max(0, int(start_idx))
    end_idx = min(n, int(end_idx))
    buy = signals["buy"]
    sell = signals["sell"]
    close = bars["close"].to_numpy(dtype=np.float64)
    ts = bars["ts"].to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    if end_idx <= start_idx:
        return TradeResult(pd.DataFrame(), _metrics_from_trades(pd.DataFrame(), fee_bps, 0.0, direction, n, bar_ms))

    # Собираем события-флипы внутри окна (векторно, без прохода по всем барам).
    b_idx = np.flatnonzero(buy[start_idx:end_idx]) + start_idx
    s_idx = np.flatnonzero(sell[start_idx:end_idx]) + start_idx
    if len(b_idx) == 0 and len(s_idx) == 0:
        events: list[tuple[int, int]] = []
    else:
        ev_idx = np.concatenate([b_idx, s_idx])
        ev_side = np.concatenate(
            [np.ones(len(b_idx), dtype=np.int8), -np.ones(len(s_idx), dtype=np.int8)]
        )
        order = np.argsort(ev_idx, kind="mergesort")
        events = list(zip(ev_idx[order].tolist(), ev_side[order].tolist()))
    if not events:
        period_ms = (end_idx - start_idx) * bar_ms
        return TradeResult(pd.DataFrame(), _metrics_from_trades(pd.DataFrame(), fee_bps, period_ms, direction, n, bar_ms))

    def add_trade(entry_i: int, exit_i: int, side: int) -> None:
        epx = float(close[entry_i])
        xpx = float(close[exit_i])
        gross = side * (xpx / epx - 1.0) * 100.0
        net = gross - 2.0 * float(fee_bps) / 100.0
        rows.append(
            {
                "entry_bar": int(entry_i),
                "exit_bar": int(exit_i),
                "entry_ts": int(ts[entry_i]) + bar_ms,
                "exit_ts": int(ts[exit_i]) + bar_ms,
                "side": int(side),
                "entry_price": epx,
                "exit_price": xpx,
                "hold_sec": int((exit_i - entry_i) * bar_ms // 1000),
                "hold_bars": int(exit_i - entry_i),
                "gross_pnl_pct": gross,
                "pnl_pct": net,
            }
        )

    if direction in ("long", "short"):
        want_side = 1 if direction == "long" else -1
        open_i: int | None = None
        for i, side in events:
            if side == want_side:
                if open_i is None:
                    open_i = i
            else:
                if open_i is not None:
                    add_trade(open_i, i, want_side)
                    open_i = None
        if open_i is not None:
            add_trade(open_i, end_idx - 1, want_side)
    else:
        # both: каждый флип закрывает предыдущую позицию и открывает новую.
        cur_side = events[0][1]
        open_i = events[0][0]
        for i, side in events[1:]:
            if side != cur_side:
                add_trade(open_i, i, cur_side)
                cur_side = side
                open_i = i
        add_trade(open_i, end_idx - 1, cur_side)

    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades = trades.sort_values("entry_ts").reset_index(drop=True)
    period_ms = float((end_idx - start_idx) * bar_ms)
    return TradeResult(trades, _metrics_from_trades(trades, fee_bps, period_ms, direction, n, bar_ms))


def buy_and_hold_metrics(bars: pd.DataFrame, fee_bps: float = 16.0) -> dict[str, Any]:
    close = bars["close"].to_numpy(dtype=np.float64)
    n = len(close)
    if n < 2:
        return {"net_pnl_pct": 0.0, "gross_pnl_pct": 0.0, "max_drawdown_pct": 0.0}
    gross = (close[-1] / close[0] - 1.0) * 100.0
    net = gross - 2.0 * fee_bps / 100.0
    eq = close / close[0] * 100.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.max((peak - eq) / peak * 100.0))
    return {
        "num_trades": 1,
        "gross_pnl_pct": float(gross),
        "net_pnl_pct": float(net),
        "max_drawdown_pct": mdd,
    }
