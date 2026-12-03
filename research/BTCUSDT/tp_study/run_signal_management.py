#!/usr/bin/env python3
"""Signal-aware trade management for the two BTCUSDT working configs.

Idea 1: while a position is open, every new same-direction entry signal
        extends the holding timeout (24/48h per signal, capped).
Idea 2: same trigger, but instead of extending time it raises the TP
        (+1/+2 pp per signal, capped).

Baseline: S1_rsi15 (short) and F1t3 (long) with TP 3%, SL 0.75%, 48h hold,
same 4-day warm-up / 2-day tail windows and 16 bps fee as tp_study.

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/tp_study/run_signal_management.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from run_tp_btc import (  # noqa: E402
    CONFIGS, FEE_BPS, GAP, HOLD_S, REGIME, SELECTION, SL, bars_15m,
    load_window, metrics,
)
from pfd_optimizer.data_loader import df_to_arrays  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

RES = HERE / "results"
TP0 = 0.03

VARIANTS: list[tuple[str, dict]] = [
    ("baseline", {}),
    ("ext24h_cap96h", dict(extend_h=24, cap_h=96)),
    ("ext48h_cap96h", dict(extend_h=48, cap_h=96)),
    ("ext24h_cap168h", dict(extend_h=24, cap_h=168)),
    ("ext48h_cap168h", dict(extend_h=48, cap_h=168)),
    ("tp+1pp_cap6", dict(tp_step=0.01, tp_cap=0.06)),
    ("tp+1pp_cap9", dict(tp_step=0.01, tp_cap=0.09)),
    ("tp+2pp_cap9", dict(tp_step=0.02, tp_cap=0.09)),
    ("tp+2pp_cap12", dict(tp_step=0.02, tp_cap=0.12)),
    ("ext48h+tp+1pp", dict(extend_h=48, cap_h=96, tp_step=0.01, tp_cap=0.06)),
]


def simulate(j: int, sig_ts, entry, px, arrays, cfg, start_ms, end_ms, side: int):
    """Simulate one trade with optional timeout extension / TP raise."""
    ts1, high1, low1, close1 = arrays["ts"], arrays["high"], arrays["low"], arrays["close"]
    e_ts, e_px = int(sig_ts[j]), float(px[j])
    deadline = e_ts + HOLD_S * 1000
    cap_deadline = e_ts + int(cfg.get("cap_h", 48)) * 3_600_000
    tp = TP0
    sl_px = e_px * (1 + SL) if side < 0 else e_px * (1 - SL)
    last_t = e_ts
    extensions = 0
    tp_raises = 0
    managed = bool(cfg.get("extend_h") or cfg.get("tp_step"))

    while True:
        horizon = min(deadline, end_ms, cap_deadline) if cfg.get("extend_h") else min(deadline, end_ms)
        next_sig = None
        if managed:
            k = int(np.searchsorted(sig_ts, last_t, side="right"))
            while k < len(sig_ts) and sig_ts[k] <= horizon:
                if entry[k]:
                    next_sig = int(sig_ts[k])
                    break
                k += 1

        seg_end = next_sig if next_sig is not None else horizon
        i0 = int(np.searchsorted(ts1, last_t, side="right"))
        i1 = int(np.searchsorted(ts1, seg_end, side="right")) - 1

        if i0 <= i1:
            if side < 0:
                sl_hits = np.nonzero(high1[i0:i1 + 1] >= sl_px)[0]
                tp_hits = np.nonzero(low1[i0:i1 + 1] <= e_px * (1 - tp))[0]
            else:
                sl_hits = np.nonzero(low1[i0:i1 + 1] <= sl_px)[0]
                tp_hits = np.nonzero(high1[i0:i1 + 1] >= e_px * (1 + tp))[0]
            sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
            tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
            diffs = np.diff(ts1[i0:i1 + 1])
            gap_at = np.nonzero(diffs > GAP * 1000)[0]
            gap_i = int(i0 + gap_at[0]) - 1 if len(gap_at) else None

            cands = []
            if gap_i is not None:
                cands.append((gap_i, "gap", float(close1[gap_i])))
            if sl_i is not None and (tp_i is None or sl_i <= tp_i):
                cands.append((sl_i, "sl", sl_px))
            if tp_i is not None:
                cands.append((tp_i, "tp", e_px * (1 - tp) if side < 0 else e_px * (1 + tp)))
            if cands:
                cands.sort(key=lambda x: x[0])
                idx, reason, px_e = cands[0]
                return {"exit_ts": int(ts1[idx]), "exit_px": float(px_e),
                        "reason": reason, "extensions": extensions,
                        "tp_raises": tp_raises, "tp": tp}

        if next_sig is not None and cfg.get("extend_h"):
            deadline = max(deadline, next_sig + int(cfg["extend_h"]) * 3_600_000)
            deadline = min(deadline, cap_deadline)
            last_t = next_sig
            extensions += 1
            continue
        if next_sig is not None and cfg.get("tp_step"):
            new_tp = min(tp + float(cfg["tp_step"]), float(cfg["tp_cap"]))
            # if price is already beyond the new target at the signal second,
            # close there at market instead of filling at the (better) TP price
            idx_s = int(np.searchsorted(ts1, next_sig, side="left"))
            if 0 <= idx_s < len(ts1):
                px_s = float(close1[idx_s])
                hit = (side < 0 and px_s <= e_px * (1 - new_tp)) or \
                      (side > 0 and px_s >= e_px * (1 + new_tp))
                if hit:
                    return {"exit_ts": int(ts1[idx_s]), "exit_px": px_s,
                            "reason": "tp_signal", "extensions": extensions,
                            "tp_raises": tp_raises + 1, "tp": new_tp}
            tp = new_tp
            last_t = next_sig
            tp_raises += 1
            continue

        # no more signals: timeout at horizon
        idx = int(np.searchsorted(ts1, horizon, side="right")) - 1
        if idx < 0:
            idx = 0
        return {"exit_ts": int(ts1[idx]), "exit_px": float(close1[idx]),
                "reason": "timeout", "extensions": extensions,
                "tp_raises": tp_raises, "tp": tp}


def run_variant(cfg, sig_ts, entry, px, arrays, start_ms, end_ms, side):
    rows = []
    j = int(np.searchsorted(sig_ts, start_ms, side="left"))
    while j < len(sig_ts) and sig_ts[j] <= end_ms:
        if not entry[j]:
            j += 1
            continue
        res = simulate(j, sig_ts, entry, px, arrays, cfg, start_ms, end_ms, side)
        e_px = float(px[j])
        pnl = (side * (res["exit_px"] / e_px - 1.0) - 2 * FEE_BPS / 1e4) * 100
        rows.append({"entry_ts": int(sig_ts[j]), "exit_ts": res["exit_ts"],
                     "pnl_pct": round(pnl, 4), "exit_reason": res["reason"],
                     "hold_sec": (res["exit_ts"] - int(sig_ts[j])) / 1000.0,
                     "extensions": res["extensions"], "tp_raises": res["tp_raises"],
                     "tp_final": res["tp"]})
        j = int(np.searchsorted(sig_ts, res["exit_ts"], side="right"))
    return pd.DataFrame(rows)


def main() -> None:
    periods = pd.read_csv(REGIME, parse_dates=["start", "end"])
    all_rows, all_trades = [], []
    for name, ccfg in CONFIGS.items():
        regime = "short" if name.startswith("S1") else "flat"
        for row in periods[periods.regime == regime].sort_values("start").itertuples():
            day = pd.Timestamp(row.start).normalize()
            day = day.tz_localize("UTC") if day.tzinfo is None else day
            end_day = pd.Timestamp(row.end).normalize()
            end_day = end_day.tz_localize("UTC") if end_day.tzinfo is None else end_day
            start_ms = int(day.value // 1_000_000)
            end_ms = int((end_day + pd.Timedelta(days=1)).value // 1_000_000) - 1
            label = f"{regime}_{day:%Y%m%d}_{end_day:%Y%m%d}"

            df = load_window(start_ms, end_ms, 4, 2)
            if df.empty:
                continue
            arrays = df_to_arrays(df)
            dint = aggregate_intervals(df, 300)
            comp = compute_pfd_components(dint, int(ccfg["window"]), "vwap", max_gap_sec=GAP)
            reg = compute_regime_features(dint, comp, price_source="vwap",
                                          autocorr_window=0, vol_window=0, max_gap_sec=GAP)
            sig = compute_signals_from_components(
                dint, comp, float(ccfg["sigma"]), signal_mode=ccfg["mode"],
                confirm_intervals=int(ccfg["confirm"]), trend_ema_span=0,
                trend_filter_mode="aligned", direction=ccfg["direction"],
                pz_weight=float(ccfg["pz"]), intz_weight=float(ccfg["intz"]),
                trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
                autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"),
                vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                vol24=reg.get("vol24"), vol1h=reg.get("vol1h"),
                volspike=reg.get("volspike"))
            sig_ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(float)
            side = -1 if ccfg["direction"] == "short" else 1
            entry = sig == side
            if ccfg["rsi"]:
                b_ts, b_rsi = bars_15m(df)
                close_t = b_ts + 15 * 60_000
                idx = np.searchsorted(close_t, sig_ts, side="right") - 1
                rsi = np.full(len(sig_ts), np.nan)
                ok = idx >= 0
                rsi[ok] = b_rsi[idx[ok]]
                entry = entry & np.isfinite(rsi) & (rsi < 50)

            for vname, vcfg in VARIANTS:
                t = run_variant(vcfg, sig_ts, entry, px, arrays, start_ms, end_ms, side)
                if t.empty:
                    all_rows.append({"config": name, "window": label, "variant": vname, **metrics(t)})
                    continue
                t["config"] = name
                t["window"] = label
                t["variant"] = vname
                all_trades.append(t)
                all_rows.append({"config": name, "window": label, "variant": vname, **metrics(t)})
            print(f"{name} {label} done", flush=True)

    per_window = pd.DataFrame(all_rows)
    per_window.to_csv(RES / "mgmt_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(RES / "mgmt_trades.csv", index=False)

    rows = []
    for (name, vname), g in trades.groupby(["config", "variant"]):
        sel_day = SELECTION[name].replace("-", "")
        sel_windows = per_window[(per_window.config == name) &
                                 (per_window.window.str.split("_").str[1] == sel_day)].window.unique()
        oos = g[~g.window.isin(sel_windows)]
        m = metrics(oos)
        pw = per_window[(per_window.config == name) & (per_window.variant == vname) &
                        (~per_window.window.isin(sel_windows))]
        m["positive_windows"] = int((pw.net > 0).sum())
        m["windows"] = int(len(pw))
        m["worst_window"] = round(float(pw.net.min()), 2) if len(pw) else 0.0
        m["selection_net"] = round(float(per_window[(per_window.config == name) &
                                                    (per_window.variant == vname) &
                                                    (per_window.window.isin(sel_windows))].net.sum()), 2)
        m["extensions"] = int((oos.extensions > 0).sum())
        m["tp_raises"] = int((oos.tp_raises > 0).sum())
        rows.append({"config": name, "variant": vname, **m})
    agg = pd.DataFrame(rows)
    agg.to_csv(RES / "mgmt_aggregate.csv", index=False)

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    for name in CONFIGS:
        print(f"\n=== {name} ===")
        print(agg[agg.config == name][
            ["variant", "trades", "net", "pf", "dd", "max_losses", "positive_windows",
             "windows", "worst_window", "avg_hold_h", "extensions", "tp_raises",
             "selection_net"]].to_string(index=False))


if __name__ == "__main__":
    main()
