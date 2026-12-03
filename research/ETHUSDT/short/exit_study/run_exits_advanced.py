#!/usr/bin/env python3
"""Advanced exit variants for ETHUSDT V5_2026_rsi50_15m (short).

Families tested here (on top of the baseline TP5/SL0.5/48h + RSI<50 15m):
  1) ATR-based SL: SL = clip(k * ATR%, 0.25%, 1%) with ATR(14) on 5m and
     ATR(900) on 1s.
  2) Partial TP: 50% at TP1 (2 / 2.5 / 3%), the rest at TP2 = 5%.
  3) Re-entry after SL while the entry signal is still active (max 1 or 2).
  4) SL from EWMA volatility of 1s returns (span 3600, scaled to 1h).

k for each estimator is calibrated on the selection window so that the median
SL at entry equals 5% ... sorry, 0.5% / 0.8% (target grid below).

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/run_exits_advanced.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)
from run_exits import (  # noqa: E402
    FEE_BPS, GAP, HOLD_S, SL, TARGET, TP, bars_from_1s, metrics, rsi_wilder,
    window_specs,
)

RES = HERE / "results"
DAY_MS = 86_400_000

# medians of the estimators at entry signals on the selection window
CALIB = {"sig_px": 0.00869, "atr5m": 0.002386, "atr1s": 0.0000700, "ewma1s": 0.006380}


def k_for(estimator: str, target: float) -> float:
    return target / CALIB[estimator]


def fixed_variants() -> list[tuple[str, dict]]:
    v = [("baseline", {})]
    for est in ("atr5m", "atr1s", "ewma1s"):
        for target in (0.005, 0.008):
            v.append((f"{est}_{int(target * 1000)}bp",
                      dict(sl_est=est, sl_target=target)))
    for tp1 in (0.02, 0.025, 0.03):
        v.append((f"partial_tp{tp1 * 100:g}", dict(partial_tp1=tp1)))
    v.append(("partial_tp2.5_be", dict(partial_tp1=0.025, partial_be=True)))
    v.append(("partial_tp2.5_sl0.8", dict(partial_tp1=0.025, sl_target=0.008)))
    v.append(("reentry1", dict(reentry=1)))
    v.append(("reentry2", dict(reentry=2)))
    return v


VARIANTS = fixed_variants()


def atr_bars(df: pd.DataFrame, minutes: int, period: int) -> tuple[np.ndarray, np.ndarray]:
    step = minutes * 60_000
    if minutes == 1:
        ts = df.ts.to_numpy(np.int64)
        high = df.high.to_numpy(float)
        low = df.low.to_numpy(float)
        close = df.close.to_numpy(float)
    else:
        bucket = (df.ts.to_numpy(np.int64) // step) * step
        g = pd.DataFrame({"ts": bucket, "high": df.high.to_numpy(float),
                          "low": df.low.to_numpy(float), "close": df.close.to_numpy(float)})
        g = g.groupby("ts", sort=True).agg(high=("high", "max"), low=("low", "min"),
                                           close=("close", "last"))
        ts = g.index.to_numpy(np.int64)
        high = g.high.to_numpy(float)
        low = g.low.to_numpy(float)
        close = g.close.to_numpy(float)
    prev = np.r_[np.nan, close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    tr = np.where(np.isfinite(tr), tr, high - low)
    atr = pd.Series(tr).rolling(period, min_periods=period).mean().to_numpy()
    return ts + step, atr / close


def ewma_vol_1s(df: pd.DataFrame, span: int = 3600) -> tuple[np.ndarray, np.ndarray]:
    ts = df.ts.to_numpy(np.int64)
    ret = pd.Series(df.close.to_numpy(float)).pct_change().fillna(0.0)
    var = (ret * ret).ewm(span=span, adjust=False).mean()
    return ts, np.sqrt(var.to_numpy()) * np.sqrt(span)


def estimator_value(ts: np.ndarray, vals: np.ndarray, t: int) -> float:
    j = int(np.searchsorted(ts, t, side="right")) - 1
    if j < 0:
        return float("nan")
    return float(vals[j])


def sl_size(cfg: dict, entry_ts: int, entry_px: float, est: dict) -> float:
    if cfg.get("sl_est"):
        raw = estimator_value(*est[cfg["sl_est"]], entry_ts)
        k = k_for(cfg["sl_est"], cfg["sl_target"])
        if np.isfinite(raw) and raw > 0:
            return float(np.clip(k * raw, 0.0025, 0.01))
        return SL
    if cfg.get("sl_target"):
        return float(cfg["sl_target"])
    return SL


def simulate(entry_ts: int, entry_px: float, sl_pct: float, cfg: dict,
             ts1, high1, low1, close1, end_ts: int):
    """Return (exit_ts, exit_px, reason, legs) for one short position."""
    i0 = int(np.searchsorted(ts1, entry_ts, side="right"))
    i_last = int(np.searchsorted(ts1, min(end_ts, entry_ts + HOLD_S * 1000), side="right")) - 1
    if i0 > i_last:
        return int(ts1[-1]), float(close1[-1]), "timeout", 1.0

    diffs = np.diff(ts1[i0:i_last + 1])
    gap_at = np.nonzero(diffs > GAP * 1000)[0]
    if len(gap_at):
        gi = int(i0 + gap_at[0]) - 1
        if gi < i0:
            gi = i0
        return int(ts1[gi]), float(close1[gi]), "gap", 1.0

    sl_px = entry_px * (1.0 + sl_pct)
    tp1 = cfg.get("partial_tp1")
    tp2 = TP

    tp1_px = entry_px * (1.0 - tp1) if tp1 else None
    tp2_px = entry_px * (1.0 - tp2)

    if not tp1:
        tp_hits = np.nonzero(low1[i0:i_last + 1] <= tp2_px)[0]
        sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
        tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
        sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
        if sl_i is not None and (tp_i is None or sl_i <= tp_i):
            return int(ts1[sl_i]), sl_px, "sl", 1.0
        if tp_i is not None:
            return int(ts1[tp_i]), tp2_px, "tp", 1.0
        return int(ts1[i_last]), float(close1[i_last]), "timeout", 1.0

    # two legs: 50% at tp1, 50% at tp2 / sl / timeout
    tp1_hits = np.nonzero(low1[i0:i_last + 1] <= tp1_px)[0]
    sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
    tp1_i = int(i0 + tp1_hits[0]) if len(tp1_hits) else None
    sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
    if sl_i is not None and (tp1_i is None or sl_i <= tp1_i):
        return int(ts1[sl_i]), sl_px, "sl", 1.0
    if tp1_i is None:
        return int(ts1[i_last]), float(close1[i_last]), "timeout", 1.0

    # first leg closed at tp1; second leg starts on the next second
    second_sl = entry_px if cfg.get("partial_be") else sl_px
    j0 = tp1_i + 1
    if j0 > i_last:
        return int(ts1[tp1_i]), tp1_px, "tp1", 1.0
    tp2_hits = np.nonzero(low1[j0:i_last + 1] <= tp2_px)[0]
    sl2_hits = np.nonzero(high1[j0:i_last + 1] >= second_sl)[0]
    tp2_i = int(j0 + tp2_hits[0]) if len(tp2_hits) else None
    sl2_i = int(j0 + sl2_hits[0]) if len(sl2_hits) else None
    if sl2_i is not None and (tp2_i is None or sl2_i <= tp2_i):
        return int(ts1[sl2_i]), second_sl, "tp1+sl", 1.0
    if tp2_i is not None:
        return int(ts1[tp2_i]), tp2_px, "tp1+tp2", 1.0
    return int(ts1[i_last]), float(close1[i_last]), "tp1+timeout", 1.0


def trade_pnl(entry_px: float, exit_px: float, legs: float, reason: str,
              cfg: dict, entry_ts: int, exit_ts: int) -> float:
    side = -1.0
    if cfg.get("partial_tp1") and reason.startswith("tp1+"):
        # 50% at TP1, 50% at the final exit
        tp1 = cfg["partial_tp1"]
        leg1 = side * ((entry_px * (1 - tp1)) / entry_px - 1.0)
        leg2 = side * (exit_px / entry_px - 1.0)
        return (0.5 * leg1 + 0.5 * leg2 - 2.0 * FEE_BPS / 1e4) * 100
    return (side * (exit_px / entry_px - 1.0) - 2.0 * FEE_BPS / 1e4) * 100


def run_variant(cfg: dict, sig_ts, entry_mask, px, arrays, sig_short, bars5, bars15,
                est, start_ts, end_ts) -> pd.DataFrame:
    ts1, high1, low1, close1 = arrays["ts"], arrays["high"], arrays["low"], arrays["close"]
    rows = []
    j = int(np.searchsorted(sig_ts, start_ts, side="left"))
    n = len(sig_ts)
    while j < n and sig_ts[j] <= end_ts:
        if not entry_mask[j]:
            j += 1
            continue
        entry_ts = int(sig_ts[j])
        entry_px = float(px[j])
        reentries = 0
        while True:
            sl_pct = sl_size(cfg, entry_ts, entry_px, est)
            exit_ts, exit_px, reason, legs = simulate(entry_ts, entry_px, sl_pct, cfg,
                                                      ts1, high1, low1, close1, end_ts)
            pnl = trade_pnl(entry_px, exit_px, legs, reason, cfg, entry_ts, exit_ts)
            rows.append({"entry_ts": entry_ts, "exit_ts": exit_ts,
                         "pnl_pct": round(pnl, 4), "exit_reason": reason,
                         "hold_sec": (exit_ts - entry_ts) / 1000.0,
                         "sl_pct": round(sl_pct * 100, 4),
                         "reentry": reentries})
            # re-entry after a stop, only if the signal is still active
            if cfg.get("reentry") and reason == "sl" and reentries < int(cfg["reentry"]):
                k = int(np.searchsorted(sig_ts, exit_ts, side="right")) - 1
                if k >= 0 and entry_mask[k]:
                    entry_ts = exit_ts
                    entry_px = exit_px
                    reentries += 1
                    continue
            break
        j = int(np.searchsorted(sig_ts, exit_ts, side="right"))
    return pd.DataFrame(rows)


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    specs = window_specs()
    all_rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        dint = aggregate_intervals(df1, 60)
        comp = compute_pfd_components(dint, 180, "vwap", max_gap_sec=GAP)
        regime = compute_regime_features(dint, comp, price_source="vwap",
                                         autocorr_window=0, vol_window=0, max_gap_sec=GAP)
        common = dict(signal_mode="reversal", confirm_intervals=1, trend_ema_span=0,
                      trend_filter_mode="aligned", trend_strength_min=0.0,
                      pz_weight=0.0, intz_weight=1.0,
                      trend_prices=dint["vwap_last"].to_numpy(float),
                      autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                      autocorr=regime.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                      vol_ratio_max=1e9, vol_ratio=regime.get("vol_ratio"),
                      vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                      vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
                      volspike=regime.get("volspike"))
        sig_short = compute_signals_from_components(dint, comp, 3.0, direction="short", **common)
        sig_ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(float)
        bars15 = bars_from_1s(df1, 15)
        bars5 = bars_from_1s(df1, 5)
        close_t = bars15[0] + 15 * 60_000
        idx = np.searchsorted(close_t, sig_ts, side="right") - 1
        rsi = np.full(len(sig_ts), np.nan)
        ok = idx >= 0
        rsi[ok] = bars15[2][idx[ok]]
        entry_mask = (sig_short == -1) & np.isfinite(rsi) & (rsi < 50)

        atr5_ts, atr5 = atr_bars(df1, 5, 14)
        atr1_ts, atr1 = atr_bars(df1, 1, 900)
        ewm_ts, ewm = ewma_vol_1s(df1)
        est = {
            "sig_px": (dint["close_last_ts"].to_numpy(np.int64), comp["sig_px"]),
            "atr5m": (atr5_ts, atr5),
            "atr1s": (atr1_ts, atr1),
            "ewma1s": (ewm_ts, ewm),
        }

        for name, cfg in VARIANTS:
            t = run_variant(cfg, sig_ts, entry_mask, px, arrays, sig_short,
                            bars5, bars15, est, spec["start"], spec["end"])
            if t.empty:
                all_rows.append({"variant": name, "window": spec["label"], **metrics(t)})
                continue
            t["variant"] = name
            t["window"] = spec["label"]
            all_trades.append(t)
            all_rows.append({"variant": name, "window": spec["label"], **metrics(t)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(all_rows)
    per_window.to_csv(RES / "adv_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(RES / "adv_trades.csv", index=False)

    other_days = sum(s["days"] for s in specs if s["label"] != TARGET)
    rows = []
    for name, _ in VARIANTS:
        g = trades[trades.variant == name]
        for scope, part in (("selection", g[g.window == TARGET]),
                            ("other_short", g[g.window != TARGET])):
            m = metrics(part)
            if scope == "other_short":
                pw = per_window[(per_window.variant == name) & (per_window.window != TARGET)]
                m["positive_windows"] = int((pw.net > 0).sum())
                m["windows"] = int(len(pw))
                if len(part):
                    adj = part.pnl_pct * 0.5 / part.sl_pct
                    m["adj_net"] = round(float(adj.sum()), 2)
                    eq = np.r_[0.0, np.cumsum(adj)]
                    m["adj_dd"] = round(float(np.max(np.maximum.accumulate(eq) - eq)), 2)
                else:
                    m["adj_net"] = 0.0
                    m["adj_dd"] = 0.0
                m["reentries"] = int((part.reentry > 0).sum()) if "reentry" in part else 0
            rows.append({"variant": name, "scope": scope, **m})
    agg = pd.DataFrame(rows)
    agg.to_csv(RES / "adv_aggregate.csv", index=False)

    oos = trades[trades.window != TARGET].copy()
    oos["year"] = pd.to_datetime(oos.entry_ts, unit="ms", utc=True).dt.year
    split = oos.pivot_table(index="variant", columns="year", values="pnl_pct",
                            aggfunc="sum").round(2)

    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 30)
    print("\n=== OOS ===")
    print(agg[agg.scope == "other_short"][
        ["variant", "trades", "net", "adj_net", "adj_dd", "expectancy", "win_rate",
         "pf", "dd", "max_losses", "avg_hold_h", "positive_windows", "windows"]].to_string(index=False))
    print("\n=== by year ===")
    print(split.to_string())


if __name__ == "__main__":
    main()
