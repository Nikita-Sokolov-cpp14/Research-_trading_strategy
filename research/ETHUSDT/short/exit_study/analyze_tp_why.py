#!/usr/bin/env python3
"""Why does a wider TP help? Per-entry outcome analysis for TP5 vs TP8.

For every entry signal (RSI<50 15m, short) computes, independently of position
blocking:
  * first-touch outcome with TP 5% / SL 0.5% / 48h
  * first-touch outcome with TP 8% / SL 0.5% / 48h
  * maximum favourable excursion (MFE) and what happens after +5%

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/analyze_tp_why.py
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
from run_exits import FEE_BPS, GAP, HOLD_S, bars_from_1s, window_specs  # noqa: E402

RES = HERE / "results"
SL = 0.005
TP5, TP8 = 0.05, 0.08


def outcome(entry_ts, entry_px, tp, ts1, high1, low1, close1, end_ts):
    i0 = int(np.searchsorted(ts1, entry_ts, side="right"))
    i_last = int(np.searchsorted(ts1, min(end_ts, entry_ts + HOLD_S * 1000), side="right")) - 1
    if i0 > i_last:
        return 0.0, "timeout", i_last
    sl_px = entry_px * (1 + SL)
    tp_px = entry_px * (1 - tp)
    tp_hits = np.nonzero(low1[i0:i_last + 1] <= tp_px)[0]
    sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
    tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
    sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
    if sl_i is not None and (tp_i is None or sl_i <= tp_i):
        px, reason, idx = sl_px, "sl", sl_i
    elif tp_i is not None:
        px, reason, idx = tp_px, "tp", tp_i
    else:
        px, reason, idx = float(close1[i_last]), "timeout", i_last
    pnl = (-1.0 * (px / entry_px - 1.0) - 2 * FEE_BPS / 1e4) * 100
    return pnl, reason, idx


def main() -> None:
    specs = window_specs()
    rows = []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        dint = aggregate_intervals(df1, 60)
        comp = compute_pfd_components(dint, 180, "vwap", max_gap_sec=GAP)
        regime = compute_regime_features(dint, comp, price_source="vwap",
                                         autocorr_window=0, vol_window=0, max_gap_sec=GAP)
        sig = compute_signals_from_components(
            dint, comp, 3.0, signal_mode="reversal", confirm_intervals=1,
            trend_ema_span=0, trend_filter_mode="aligned", direction="short",
            pz_weight=0.0, intz_weight=1.0,
            trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
            autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
            autocorr=regime.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
            vol_ratio_max=1e9, vol_ratio=regime.get("vol_ratio"),
            vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
            vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
            volspike=regime.get("volspike"))
        sig_ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(float)
        bars15 = bars_from_1s(df1, 15)
        close_t = bars15[0] + 15 * 60_000
        idx = np.searchsorted(close_t, sig_ts, side="right") - 1
        rsi = np.full(len(sig_ts), np.nan)
        ok = idx >= 0
        rsi[ok] = bars15[2][idx[ok]]
        entry = (sig == -1) & np.isfinite(rsi) & (rsi < 50)

        ts1, high1, low1, close1 = arrays["ts"], arrays["high"], arrays["low"], arrays["close"]
        for j in np.nonzero(entry)[0]:
            e_ts, e_px = int(sig_ts[j]), float(px[j])
            p5, r5, _ = outcome(e_ts, e_px, TP5, ts1, high1, low1, close1, spec["end"])
            p8, r8, _ = outcome(e_ts, e_px, TP8, ts1, high1, low1, close1, spec["end"])
            grid = {f"p{int(t * 100)}": outcome(e_ts, e_px, t, ts1, high1, low1,
                                                close1, spec["end"])[0]
                    for t in (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12)}
            i0 = int(np.searchsorted(ts1, e_ts, side="right"))
            i_l = int(np.searchsorted(ts1, min(spec["end"], e_ts + HOLD_S * 1000), side="right")) - 1
            if i0 <= i_l:
                mfe = (e_px - low1[i0:i_l + 1].min()) / e_px * 100
            else:
                mfe = 0.0
            rows.append({"window": spec["label"], "entry_ts": e_ts,
                         "mfe": mfe, "p5": p5, "r5": r5, "p8": p8, "r8": r8, **grid})
        print(f"done {spec['label']}", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(RES / "tp_why_entries.csv", index=False)
    T = "short_20260518_20260615"
    oos = d[d.window != T]
    sel = d[d.window == T]

    def report(x, name):
        print(f"\n=== {name}: entries={len(x)} ===")
        print("MFE distribution (%):")
        for q in (2, 3, 4, 5, 6, 7, 8, 10):
            print(f"  >= {q}%: {(x.mfe >= q).mean() * 100:5.1f}%")
        tp5 = x[x.r5 == "tp"]
        print(f"reached +5%: {len(tp5)} ({len(tp5) / len(x) * 100:.1f}%)")
        if len(tp5):
            print(f"  of those, reached +8% before SL/timeout: "
                  f"{(tp5.r8 == 'tp').mean() * 100:.1f}%")
            print(f"  mean PnL if TP5: {tp5.p5.mean():.2f}% | if TP8: {tp5.p8.mean():.2f}%")
        print(f"mean PnL per entry: TP5 {x.p5.mean():.3f}% | TP8 {x.p8.mean():.3f}%")
        print("TP8 outcome for entries that hit +5% first:")
        print(tp5.r8.value_counts().to_string())

    report(oos, "OOS entries (no blocking)")
    report(sel, "selection entries (no blocking)")

    print("\n=== mean PnL per entry by TP (no blocking) ===")
    cols = [c for c in oos.columns if c.startswith("p") and c[1:].isdigit()]
    tbl = pd.DataFrame({
        "TP%": [int(c[1:]) for c in cols],
        "OOS_mean": [oos[c].mean() for c in cols],
        "OOS_sum": [oos[c].sum() for c in cols],
        "sel_mean": [sel[c].mean() for c in cols],
    })
    print(tbl.round(3).to_string(index=False))

    tp5 = oos[oos.r5 == "tp"]
    print("\nconditional continuation (OOS, entries that hit +5% first):")
    for q in (6, 7, 8, 9, 10, 12):
        print(f"  P(reach +{q}% | reach +5%) = {(tp5.mfe >= q).mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
