#!/usr/bin/env python3
"""Does raising TP help the two BTCUSDT working configs?

  S1_rsi15 : 300s/W60/s2 momentum short p1i1 c1 SL0.75 + RSI<50 15m
  F1t3     : 300s/W360/s2 momentum long p0i1 c0 SL0.75

For each regime window (with 4-day warm-up, 2-day tail for exits) and each
TP in a grid, it runs the sequential one-position backtest and reports
stability metrics against the current TP (3%).

Data: monthly 1s parquet slices in /tmp/opencode/corr/btc
(built by research/correlation/build_slices.py).

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/tp_study/run_tp_btc.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.data_loader import df_to_arrays  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

SLICES = Path("/tmp/opencode/corr/btc")
REGIME = ROOT / "research/BTCUSDT/out/regime_lsfb/regime_periods_ema_20_100_c3.csv"
RES = HERE / "results"
DAY_MS = 86_400_000
GAP = 3600
HOLD_S = 172800
FEE_BPS = 16.0
SL = 0.0075
TP_GRID = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15]

CONFIGS = {
    "S1_rsi15": dict(direction="short", window=60, sigma=2.0, mode="momentum",
                     pz=1.0, intz=1.0, confirm=1, rsi=True),
    "F1t3": dict(direction="long", window=360, sigma=2.0, mode="momentum",
                 pz=0.0, intz=1.0, confirm=0, rsi=False),
}
SELECTION = {"S1_rsi15": "2025-10-24", "F1t3": "2025-08-02"}
TAILS = {"S1_rsi15": 2, "F1t3": 2}


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def bars_15m(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    step = 15 * 60_000
    bucket = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": bucket, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    ts = g.ts.first().index.to_numpy(np.int64)
    close = g.close.last().to_numpy(float)
    return ts, rsi_wilder(pd.Series(close)).to_numpy(float)


def load_window(start_ms: int, end_ms: int, warm_days: int, tail_days: int) -> pd.DataFrame:
    lo = start_ms - warm_days * DAY_MS
    hi = end_ms + tail_days * DAY_MS
    parts = []
    for f in sorted(SLICES.glob("*.parquet")):
        df = pd.read_parquet(f)
        if df.empty or df.ts.iloc[-1] < lo or df.ts.iloc[0] > hi:
            continue
        parts.append(df[(df.ts >= lo) & (df.ts <= hi)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                    dd=0.0, max_losses=0, avg_hold_h=0.0)
    pnl = trades.sort_values("entry_ts").pnl_pct.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return dict(trades=int(len(pnl)), net=round(float(pnl.sum()), 2),
                expectancy=round(float(pnl.mean()), 3),
                win_rate=round(float((pnl > 0).mean() * 100), 1),
                pf=round(float(min(pf, 999.0)), 2), dd=round(dd, 2),
                max_losses=best,
                avg_hold_h=round(float(trades["hold_sec"].mean()) / 3600, 1))


def run_tp(sig_ts, entry, px, arrays, tp, start_ms, end_ms, side: int) -> pd.DataFrame:
    ts1, high1, low1, close1 = arrays["ts"], arrays["high"], arrays["low"], arrays["close"]
    rows = []
    j = int(np.searchsorted(sig_ts, start_ms, side="left"))
    while j < len(sig_ts) and sig_ts[j] <= end_ms:
        if not entry[j]:
            j += 1
            continue
        e_ts, e_px = int(sig_ts[j]), float(px[j])
        i0 = int(np.searchsorted(ts1, e_ts, side="right"))
        i_last = int(np.searchsorted(ts1, min(end_ms, e_ts + HOLD_S * 1000), side="right")) - 1
        if i0 > i_last:
            j += 1
            continue
        diffs = np.diff(ts1[i0:i_last + 1])
        gap_at = np.nonzero(diffs > GAP * 1000)[0]
        if side < 0:
            sl_px, tp_px = e_px * (1 + SL), e_px * (1 - tp)
            sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
            tp_hits = np.nonzero(low1[i0:i_last + 1] <= tp_px)[0]
        else:
            sl_px, tp_px = e_px * (1 - SL), e_px * (1 + tp)
            sl_hits = np.nonzero(low1[i0:i_last + 1] <= sl_px)[0]
            tp_hits = np.nonzero(high1[i0:i_last + 1] >= tp_px)[0]
        sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
        tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
        if len(gap_at):
            gi = max(int(i0 + gap_at[0]) - 1, i0)
            px_e, reason, idx = float(close1[gi]), "gap", gi
        elif sl_i is not None and (tp_i is None or sl_i <= tp_i):
            px_e, reason, idx = sl_px, "sl", sl_i
        elif tp_i is not None:
            px_e, reason, idx = tp_px, "tp", tp_i
        else:
            px_e, reason, idx = float(close1[i_last]), "timeout", i_last
        pnl = (side * (px_e / e_px - 1.0) - 2 * FEE_BPS / 1e4) * 100
        rows.append({"entry_ts": e_ts, "exit_ts": int(ts1[idx]),
                     "pnl_pct": round(pnl, 4), "exit_reason": reason,
                     "hold_sec": (int(ts1[idx]) - e_ts) / 1000.0})
        j = int(np.searchsorted(sig_ts, int(ts1[idx]), side="right"))
    return pd.DataFrame(rows)


def keep_entries(trades: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
    if trades.empty:
        return trades
    return trades[(trades.entry_ts >= start_ms) & (trades.entry_ts <= end_ms)]


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(REGIME, parse_dates=["start", "end"])
    all_rows, all_trades = [], []
    for name, cfg in CONFIGS.items():
        regime = "short" if name.startswith("S1") else "flat"
        sel_day = pd.Timestamp(SELECTION[name], tz="UTC")
        wins = periods[periods.regime == regime].sort_values("start")
        for row in wins.itertuples():
            day = pd.Timestamp(row.start).normalize()
            if day.tzinfo is None:
                day = day.tz_localize("UTC")
            label = f"{regime}_{day:%Y%m%d}_{pd.Timestamp(row.end).normalize():%Y%m%d}"
            start_ms = int(day.value // 1_000_000)
            end_day = pd.Timestamp(row.end).normalize()
            if end_day.tzinfo is None:
                end_day = end_day.tz_localize("UTC")
            end_ms = int((end_day + pd.Timedelta(days=1)).value // 1_000_000) - 1

            df = load_window(start_ms, end_ms, 4, 2)
            if df.empty:
                continue
            arrays = df_to_arrays(df)
            dint = aggregate_intervals(df, 300)
            comp = compute_pfd_components(dint, int(cfg["window"]), "vwap", max_gap_sec=GAP)
            regime_f = compute_regime_features(dint, comp, price_source="vwap",
                                               autocorr_window=0, vol_window=0, max_gap_sec=GAP)
            sig = compute_signals_from_components(
                dint, comp, float(cfg["sigma"]), signal_mode=cfg["mode"],
                confirm_intervals=int(cfg["confirm"]), trend_ema_span=0,
                trend_filter_mode="aligned", direction=cfg["direction"],
                pz_weight=float(cfg["pz"]), intz_weight=float(cfg["intz"]),
                trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
                autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                autocorr=regime_f.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                vol_ratio_max=1e9, vol_ratio=regime_f.get("vol_ratio"),
                vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                vol24=regime_f.get("vol24"), vol1h=regime_f.get("vol1h"),
                volspike=regime_f.get("volspike"))
            sig_ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(float)
            entry = sig == (-1 if cfg["direction"] == "short" else 1)
            if cfg["rsi"]:
                b_ts, b_rsi = bars_15m(df)
                close_t = b_ts + 15 * 60_000
                idx = np.searchsorted(close_t, sig_ts, side="right") - 1
                rsi = np.full(len(sig_ts), np.nan)
                ok = idx >= 0
                rsi[ok] = b_rsi[idx[ok]]
                entry = entry & np.isfinite(rsi) & (rsi < 50)

            for tp in TP_GRID:
                side = -1 if cfg["direction"] == "short" else 1
                t = run_tp(sig_ts, entry, px, arrays, tp, start_ms, end_ms, side)
                t = keep_entries(t, start_ms, end_ms)
                if t.empty:
                    all_rows.append({"config": name, "window": label, "tp": tp, **metrics(t)})
                    continue
                t["config"] = name
                t["window"] = label
                t["tp"] = tp
                all_trades.append(t)
                all_rows.append({"config": name, "window": label, "tp": tp, **metrics(t)})
            print(f"{name} {label} done", flush=True)

    per_window = pd.DataFrame(all_rows)
    per_window.to_csv(RES / "tp_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(RES / "tp_trades.csv", index=False)

    agg_rows = []
    for (name, tp), g in trades.groupby(["config", "tp"]):
        sel_day = SELECTION[name].replace("-", "")
        sel = per_window[(per_window.config == name) & (per_window.tp == tp) &
                         (per_window.window.str.split("_").str[1] == sel_day)]
        oos = g[~g.window.isin(sel.window)]
        m = metrics(oos)
        pw = per_window[(per_window.config == name) & (per_window.tp == tp) &
                        (~per_window.window.isin(sel.window))]
        m["positive_windows"] = int((pw.net > 0).sum())
        m["windows"] = int(len(pw))
        m["worst_window"] = round(float(pw.net.min()), 2) if len(pw) else 0.0
        m["std_windows"] = round(float(pw.net.std()), 2) if len(pw) else 0.0
        m["selection_net"] = round(float(sel.net.sum()), 2)
        agg_rows.append({"config": name, "tp": tp, **m})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(RES / "tp_aggregate.csv", index=False)

    trades["year"] = pd.to_datetime(trades.entry_ts, unit="ms", utc=True).dt.year
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 30)
    for name in CONFIGS:
        a = agg[agg.config == name].sort_values("tp")
        print(f"\n=== {name} (OOS) ===")
        print(a[["tp", "trades", "net", "pf", "dd", "max_losses", "positive_windows",
                 "windows", "worst_window", "std_windows", "selection_net"]].to_string(index=False))
        print("by year:")
        oos = trades[(trades.config == name)]
        print(oos.pivot_table(index="tp", columns="year", values="pnl_pct",
                              aggfunc="sum").round(2).to_string())


if __name__ == "__main__":
    main()
