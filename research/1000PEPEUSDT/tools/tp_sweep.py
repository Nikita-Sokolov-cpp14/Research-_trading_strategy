#!/usr/bin/env python3
"""TP sweep 6-12% for the already selected 1000PEPEUSDT variants.

Reads a variants CSV (one row per variant, optional RSI filter) and, for every
OOS window of the regime and every TP in the grid, runs the same backtest as
validate_rsi_generic.py.  SL is kept fixed per variant.

Usage:
    PYTHONPATH=. python3 research/1000PEPEUSDT/tools/tp_sweep.py \
        research/1000PEPEUSDT/tp_variants.csv research/1000PEPEUSDT/tp_sweep \
        long_20260829_20261010 /tmp/opencode/pepe_windows long
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

WINDOW_DIR = Path("/tmp/opencode/pepe_windows")
FEE_BPS = 16.0
GAP = 3600
DAY_MS = 86_400_000
TP_GRID = [0.03, 0.04, 0.06, 0.08, 0.10, 0.12]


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


def bars_from_1s(df: pd.DataFrame, minutes: int) -> tuple[np.ndarray, np.ndarray]:
    step = minutes * 60_000
    bucket = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": bucket, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    ts = g.ts.first().index.to_numpy(np.int64)
    close = g.close.last().to_numpy(float)
    return ts, rsi_wilder(pd.Series(close)).to_numpy(float)


def rsi_at(entry_ts: np.ndarray, bars: tuple[np.ndarray, np.ndarray], minutes: int) -> np.ndarray:
    close_t = bars[0] + minutes * 60_000
    idx = np.searchsorted(close_t, entry_ts, side="right") - 1
    out = np.full(len(entry_ts), np.nan)
    ok = idx >= 0
    out[ok] = bars[1][idx[ok]]
    return out


def metrics(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return dict(trades=0, net=0.0, pf=0.0, dd=0.0, max_losses=0, win_rate=0.0,
                    avg_hold_h=0.0)
    pnl = trades.sort_values("entry_ts").pnl_pct.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = wins.sum() if len(wins) else 0.0
    gl = -losses.sum() if len(losses) else 0.0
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
                pf=round(float(gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)), 2),
                dd=round(dd, 2), max_losses=best,
                win_rate=round(float((pnl > 0).mean() * 100), 1),
                avg_hold_h=round(float(trades.hold_sec.mean()) / 3600, 1))


def window_specs(target: str, regime: str):
    specs = []
    for f in sorted(WINDOW_DIR.glob(f"{regime}_*.csv")):
        if f.stem == target:
            continue
        _, start, end = f.stem.split("_")
        s = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
        e = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=f.stem, file=f, start=s, end=e,
                          days=(e - s + 1) / DAY_MS))
    return specs


def main() -> None:
    variants_file = Path(sys.argv[1])
    out = Path(sys.argv[2])
    target = sys.argv[3]
    window_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else WINDOW_DIR
    regime = sys.argv[5] if len(sys.argv) > 5 else "long"
    out.mkdir(parents=True, exist_ok=True)
    variants = pd.read_csv(variants_file).set_index("id")
    specs = window_specs(target, regime)
    print(f"regime={regime} windows={len(specs)} variants={len(variants)}")

    rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        bars5 = bars_from_1s(df1, 5)
        bars15 = bars_from_1s(df1, 15)
        for interval, grp in variants.groupby("interval_sec"):
            dint = aggregate_intervals(df1, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(float)
            cache = {}
            for vid, c in grp.iterrows():
                wkey = int(c.window_size)
                if wkey not in cache:
                    comp = compute_pfd_components(dint, wkey, "vwap", max_gap_sec=GAP)
                    reg = compute_regime_features(dint, comp, price_source="vwap",
                                                  autocorr_window=0, vol_window=0,
                                                  max_gap_sec=GAP)
                    cache[wkey] = (comp, reg)
                comp, reg = cache[wkey]
                skey = (wkey, float(c.sigma), c.signal_mode, float(c.pz_weight),
                        float(c.intz_weight), int(c.confirm_intervals), c.direction)
                if skey not in cache:
                    cache[skey] = compute_signals_from_components(
                        dint, comp, float(c.sigma), signal_mode=str(c.signal_mode),
                        confirm_intervals=int(c.confirm_intervals), trend_ema_span=0,
                        trend_filter_mode="aligned", direction=str(c.direction),
                        pz_weight=float(c.pz_weight), intz_weight=float(c.intz_weight),
                        trend_prices=dint["vwap_last"].to_numpy(float),
                        trend_strength_min=0.0, autocorr_window=0,
                        autocorr_mode="follow", autocorr_threshold=0.0,
                        autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                        vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"),
                        vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                        vol24=reg.get("vol24"), vol1h=reg.get("vol1h"),
                        volspike=reg.get("volspike"))
                signal = cache[skey]
                tf = c.get("rsi_timeframe")
                if isinstance(tf, str) and tf:
                    minutes = 15 if tf == "15m" else 5
                    bars = bars15 if minutes == 15 else bars5
                    r = rsi_at(ts, bars, minutes)
                    if str(c.get("rsi_comparison", ">")) == ">":
                        mask = np.isfinite(r) & (r > 50)
                    else:
                        mask = np.isfinite(r) & (r < 50)
                    signal = np.where(mask, signal, 0)
                for tp in TP_GRID:
                    res = run_backtest(ts, signal.astype(np.int8), px, arrays,
                                       float(tp), float(c.stop_loss), 172800,
                                       FEE_BPS, True, start_ts=spec["start"],
                                       end_ts=spec["end"], max_gap_sec=GAP)
                    t = res.to_frame()
                    if t.empty:
                        rows.append({"variant": vid, "tp": tp, "window": spec["label"],
                                     **metrics(t)})
                        continue
                    t["variant"] = vid
                    t["tp"] = tp
                    t["window"] = spec["label"]
                    t["year"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
                    all_trades.append(t)
                    rows.append({"variant": vid, "tp": tp, "window": spec["label"],
                                 **metrics(t)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(rows)
    per_window.to_csv(out / "tp_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(out / "tp_trades.csv", index=False)

    agg = []
    for (vid, tp), g in trades.groupby(["variant", "tp"]):
        pnl = g.sort_values("entry_ts").pnl_pct.to_numpy(float)
        top = np.sort(pnl)[::-1]
        w = g.groupby("window").pnl_pct.sum()
        m = metrics(g)
        m.update({"variant": vid, "tp": tp,
                  "positive_windows": int((w > 0).sum()),
                  "windows": int(len(w)),
                  "worst_window": round(float(w.min()), 2),
                  "ex_top3": round(float(pnl.sum() - top[:3].sum()), 2),
                  "net_2026": round(float(g[g.year == 2026].pnl_pct.sum()), 2)})
        agg.append(m)
    agg = pd.DataFrame(agg).sort_values(["variant", "tp"])
    agg.to_csv(out / "tp_aggregate.csv", index=False)
    pd.set_option("display.width", 280)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
