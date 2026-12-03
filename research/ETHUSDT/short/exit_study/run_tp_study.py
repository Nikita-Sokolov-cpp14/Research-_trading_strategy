#!/usr/bin/env python3
"""Adaptive take-profit study for ETHUSDT V5_2026_rsi50_15m (short).

Baseline: SL 0.5%, TP 5%, hold 48h, RSI<50 15m entry filter.
Tested:
  * fixed TP 3/4/6/8% (shape of net vs TP)
  * TP = clip(k * estimator, 2%, 10%) for sig_px / ATR5m / ATR1s / EWMA1s,
    with k calibrated on the selection window so that median TP = 4/5/6%
  * volatility-normalised TP+SL with fixed RR: SL = clip(0.575*sig_px, 0.25%, 1%),
    TP = R * SL for R = 5/7/10

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/run_tp_study.py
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
    FEE_BPS, GAP, HOLD_S, SL, TARGET, TP, bars_from_1s, metrics, window_specs,
)
from run_exits_advanced import atr_bars, ewma_vol_1s  # noqa: E402

RES = HERE / "results"

# medians of the estimators at entry signals on the selection window (see
# calibrate_vol.py); used to calibrate k so that median TP = target
CALIB = {"sig_px": 0.00869, "atr5m": 0.002386, "atr1s": 0.0000700, "ewma1s": 0.006380}
TP_FLOOR, TP_CAP = 0.02, 0.10
SL_EST = "sig_px"
SL_CALIB = 0.00869


def variants() -> list[tuple[str, dict]]:
    v = [("baseline", {}), ("fixed_tp3", dict(tp=0.03)), ("fixed_tp4", dict(tp=0.04))]
    for tp in (0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15):
        v.append((f"fixed_tp{int(tp * 100)}", dict(tp=tp)))
    for est in ("sig_px", "atr5m", "atr1s", "ewma1s"):
        for target in (0.04, 0.05, 0.06):
            v.append((f"tp_{est}_{int(target * 100)}",
                      dict(tp_est=est, tp_target=target)))
    for r in (5, 7, 10, 12, 15):
        v.append((f"vol_rr{r}", dict(tp_est=SL_EST, tp_target=None, vol_rr=r)))
    return v


VARIANTS = variants()


def estimator_value(ts: np.ndarray, vals: np.ndarray, t: int) -> float:
    j = int(np.searchsorted(ts, t, side="right")) - 1
    if j < 0:
        return float("nan")
    return float(vals[j])


def sizes(cfg: dict, entry_ts: int, est: dict) -> tuple[float, float]:
    """Return (sl_pct, tp_pct) for a short entry."""
    if cfg.get("vol_rr"):
        raw = estimator_value(*est[SL_EST], entry_ts)
        sl = float(np.clip((0.005 / SL_CALIB) * raw, 0.0025, 0.01)) if np.isfinite(raw) and raw > 0 else SL
        tp = float(np.clip(cfg["vol_rr"] * sl, TP_FLOOR, TP_CAP))
        return sl, tp
    sl = SL
    if cfg.get("tp_est"):
        raw = estimator_value(*est[cfg["tp_est"]], entry_ts)
        k = cfg["tp_target"] / CALIB[cfg["tp_est"]]
        tp = float(np.clip(k * raw, TP_FLOOR, TP_CAP)) if np.isfinite(raw) and raw > 0 else TP
        return sl, tp
    return sl, float(cfg.get("tp", TP))  # fixed TP is not clipped


def simulate(entry_ts: int, entry_px: float, sl_pct: float, tp_pct: float,
             ts1, high1, low1, close1, end_ts: int):
    i0 = int(np.searchsorted(ts1, entry_ts, side="right"))
    i_last = int(np.searchsorted(ts1, min(end_ts, entry_ts + HOLD_S * 1000), side="right")) - 1
    if i0 > i_last:
        return int(ts1[-1]), float(close1[-1]), "timeout"

    diffs = np.diff(ts1[i0:i_last + 1])
    gap_at = np.nonzero(diffs > GAP * 1000)[0]
    if len(gap_at):
        gi = max(int(i0 + gap_at[0]) - 1, i0)
        return int(ts1[gi]), float(close1[gi]), "gap"

    sl_px = entry_px * (1.0 + sl_pct)
    tp_px = entry_px * (1.0 - tp_pct)
    tp_hits = np.nonzero(low1[i0:i_last + 1] <= tp_px)[0]
    sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
    tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
    sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
    if sl_i is not None and (tp_i is None or sl_i <= tp_i):
        return int(ts1[sl_i]), sl_px, "sl"
    if tp_i is not None:
        return int(ts1[tp_i]), tp_px, "tp"
    return int(ts1[i_last]), float(close1[i_last]), "timeout"


def run_variant(cfg: dict, sig_ts, entry_mask, px, arrays, est,
                start_ts, end_ts) -> pd.DataFrame:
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
        sl_pct, tp_pct = sizes(cfg, entry_ts, est)
        exit_ts, exit_px, reason = simulate(entry_ts, entry_px, sl_pct, tp_pct,
                                            ts1, high1, low1, close1, end_ts)
        pnl = (-1.0 * (exit_px / entry_px - 1.0) - 2.0 * FEE_BPS / 1e4) * 100
        rows.append({"entry_ts": entry_ts, "exit_ts": exit_ts,
                     "pnl_pct": round(pnl, 4), "exit_reason": reason,
                     "hold_sec": (exit_ts - entry_ts) / 1000.0,
                     "sl_pct": round(sl_pct * 100, 4),
                     "tp_pct": round(tp_pct * 100, 4)})
        j = int(np.searchsorted(sig_ts, exit_ts, side="right"))
    return pd.DataFrame(rows)


def main() -> None:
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
        close_t = bars15[0] + 15 * 60_000
        idx = np.searchsorted(close_t, sig_ts, side="right") - 1
        rsi = np.full(len(sig_ts), np.nan)
        ok = idx >= 0
        rsi[ok] = bars15[2][idx[ok]]
        entry_mask = (sig_short == -1) & np.isfinite(rsi) & (rsi < 50)

        atr5_ts, atr5 = atr_bars(df1, 5, 14)
        atr1_ts, atr1 = atr_bars(df1, 1, 900)
        ewm_ts, ewm = ewma_vol_1s(df1)
        est = {"sig_px": (sig_ts, comp["sig_px"]), "atr5m": (atr5_ts, atr5),
               "atr1s": (atr1_ts, atr1), "ewma1s": (ewm_ts, ewm)}

        for name, cfg in VARIANTS:
            t = run_variant(cfg, sig_ts, entry_mask, px, arrays, est, spec["start"], spec["end"])
            if t.empty:
                all_rows.append({"variant": name, "window": spec["label"], **metrics(t)})
                continue
            t["variant"] = name
            t["window"] = spec["label"]
            all_trades.append(t)
            all_rows.append({"variant": name, "window": spec["label"], **metrics(t)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(all_rows)
    per_window.to_csv(RES / "tp_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(RES / "tp_trades.csv", index=False)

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
                    m["median_tp"] = round(float(part.tp_pct.median()), 2)
            rows.append({"variant": name, "scope": scope, **m})
    agg = pd.DataFrame(rows)
    agg.to_csv(RES / "tp_aggregate.csv", index=False)

    oos = trades[trades.window != TARGET].copy()
    oos["year"] = pd.to_datetime(oos.entry_ts, unit="ms", utc=True).dt.year
    split = oos.pivot_table(index="variant", columns="year", values="pnl_pct",
                            aggfunc="sum").round(2)

    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 30)
    print("\n=== OOS ===")
    print(agg[agg.scope == "other_short"][
        ["variant", "trades", "net", "adj_net", "adj_dd", "median_tp", "win_rate",
         "pf", "dd", "max_losses", "avg_hold_h", "positive_windows", "windows"]].to_string(index=False))
    print("\n=== by year ===")
    print(split.to_string())


if __name__ == "__main__":
    main()
