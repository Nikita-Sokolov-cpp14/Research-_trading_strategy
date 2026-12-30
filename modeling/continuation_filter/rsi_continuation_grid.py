#!/usr/bin/env python3
"""Apply the counter-trend RSI filter in continuation mode (JUP / OP / DOGE).

Counter-trend filter (live/trend_filter):
  long  blocked when RSI14(T) < threshold
  short blocked when RSI14(T) > threshold

Continuation-mode variant tested here (same Wilder RSI14, same closed-bar rule):
  long  blocked when RSI14(T) > threshold   (strong up-trend / overbought)
  short blocked when RSI14(T) < threshold   (strong down-trend / oversold)

Timeframes T: 5m, 15m, 30m, 1h, 2h, 4h, 8h, 1d.
Long thresholds: 55,60,65,70,75,80; short thresholds: 45,40,35,30,25,20.

Causal mapping:
  D = ((signal_ts // interval_ms) + 1) * interval_ms
  q = ((D // tf_ms) - 1) * tf_ms   (latest closed TF bar at decision time)

Baseline signals are existing causal signals from out/<SYM>_signals.npz
(already including current live/built-in RSI filters). Fees: 16 bps/side.

Outputs:
  out/rsi_continuation_baselines.csv
  out/rsi_continuation_backtests.csv
  out/rsi_continuation_summary.csv
"""
from __future__ import annotations

import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))
sys.path.insert(0, str(HERE))

from generate_portfolio import CONFIGS, GAP  # noqa: E402
from limit_model import simulate_market  # noqa: E402
from medium_candle_grid import load_symbol, resample_ohlc  # noqa: E402

OUT = HERE / "out"
TMP_ROOT = Path("/tmp/opencode/medium_candle_tmp")
SYMS = ["JUPUSDT", "OPUSDT", "DOGEUSDT"]
FEE = 16.0
MAX_HOLD = 172_800
TFS = [
    ("5m", 300_000), ("15m", 900_000), ("30m", 1_800_000),
    ("1h", 3_600_000), ("2h", 7_200_000), ("4h", 14_400_000),
    ("8h", 28_800_000), ("1d", 86_400_000),
]
LONG_THS = [55, 60, 65, 70, 75, 80]
SHORT_THS = [45, 40, 35, 30, 25, 20]
PERIOD = 14


def rsi(series: pd.Series, period: int = PERIOD) -> pd.Series:
    d = series.diff()
    g = d.clip(lower=0)
    l = (-d).clip(lower=0)
    ag = g.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = l.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def map_causal_float(ts: np.ndarray, interval_ms: int, keys: np.ndarray,
                     vals: np.ndarray, tf_ms: int) -> np.ndarray:
    D = ((ts // interval_ms) + 1) * interval_ms
    q = ((D // tf_ms) - 1) * tf_ms
    idx = np.searchsorted(keys, q, side="left")
    ok = (idx < len(keys)) & (keys[np.clip(idx, 0, len(keys) - 1)] == q)
    out = np.full(len(ts), np.nan)
    out[ok] = vals[idx[ok]]
    return out


def metrics(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(n=0, tp=0, sl=0, timeout=0, win=0, net=0.0, dd=0.0, max_losses=0)
    x = t.sort_values("entry_ts")
    p = x.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(x.sort_values("exit_ts").pnl_pct.to_numpy(float))]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in p:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return dict(
        n=len(x), tp=int((x.exit_type == "tp").sum()),
        sl=int((x.exit_type == "sl").sum()),
        timeout=int((x.exit_type == "timeout").sum()),
        win=int((p > 0).sum()), net=round(float(p.sum()), 2),
        dd=round(dd, 2), max_losses=int(best),
    )


def year_net(t: pd.DataFrame) -> dict[int, float]:
    if t.empty:
        return {2024: 0.0, 2025: 0.0, 2026: 0.0}
    y = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
    return {yr: round(float(t.loc[y == yr, "pnl_pct"].sum()), 2) for yr in (2024, 2025, 2026)}


def main():
    t0 = time.time()
    rows, base_rows = [], []
    for sym in SYMS:
        print(f"\n=== {sym} ===", flush=True)
        arrays, bars5 = load_symbol(sym)
        gap_pos = np.flatnonzero(np.diff(np.asarray(arrays["ts"])) > GAP * 1000)
        rsi_by_tf = {}
        for label, tf_ms in TFS:
            bar = resample_ohlc(bars5, tf_ms)
            keys = bar["k"].to_numpy(np.int64)
            vals = rsi(pd.Series(bar["close"].to_numpy(float)), PERIOD).to_numpy(float)
            rsi_by_tf[label] = (keys, vals)
        sigz = np.load(OUT / f"{sym}_signals.npz")
        for c in CONFIGS[sym]:
            cfg = c["name"]
            direction = 1 if c["direction"] == "long" else -1
            interval_ms = int(c["interval"]) * 1000
            s_ts = sigz[f"{cfg}_ts"]
            s_dir = sigz[f"{cfg}_dir"]
            s_px = sigz[f"{cfg}_px"]
            base = simulate_market(s_ts, s_dir, s_px, arrays, gap_pos, fee=FEE,
                                   tp=float(c["tp"]), sl=float(c["sl"]),
                                   max_hold=MAX_HOLD)
            bm = metrics(base)
            byn = year_net(base)
            base_rows.append(dict(symbol=sym, config=cfg, direction=c["direction"],
                                  interval_sec=int(c["interval"]), **bm,
                                  **{f"net_{y}": byn[y] for y in (2024, 2025, 2026)}))
            base_idx = np.searchsorted(s_ts, base.entry_ts.to_numpy(np.int64), side="left")
            if len(base_idx):
                ok = (base_idx < len(s_ts)) & (s_ts[base_idx] == base.entry_ts.to_numpy(np.int64))
                assert ok.all()
            base_pnl = base.pnl_pct.to_numpy(float)
            base_tp = (base.exit_type.to_numpy() == "tp")
            print(f"  {cfg}: baseline n={len(base)} net={bm['net']:+.2f} signals={len(s_ts)}", flush=True)
            ths = LONG_THS if direction > 0 else SHORT_THS
            for label, tf_ms in TFS:
                keys, rv = rsi_by_tf[label]
                vals = map_causal_float(s_ts, interval_ms, keys, rv, tf_ms)
                ev_vals = vals[base_idx] if len(base_idx) else np.array([], dtype=float)
                for th in ths:
                    mask = np.isfinite(vals) & ((vals > th) if direction > 0 else (vals < th))
                    emask = np.isfinite(ev_vals) & ((ev_vals > th) if direction > 0 else (ev_vals < th))
                    if mask.any():
                        t = simulate_market(s_ts[~mask], s_dir[~mask], s_px[~mask], arrays,
                                            gap_pos, fee=FEE, tp=float(c["tp"]),
                                            sl=float(c["sl"]), max_hold=MAX_HOLD)
                        fm = metrics(t)
                        fyn = year_net(t)
                    else:
                        fm = bm
                        fyn = byn
                    cp = base_pnl[emask]
                    kp = base_pnl[~emask]
                    if len(cp) >= 2 and len(kp) >= 2:
                        pv = stats.ttest_ind(cp, kp, equal_var=False,
                                             alternative="less").pvalue
                    else:
                        pv = np.nan
                    rows.append(dict(
                        symbol=sym, config=cfg, direction=c["direction"],
                        interval_sec=int(c["interval"]), tf=label, tf_ms=tf_ms,
                        rsi_period=PERIOD, threshold=int(th),
                        mode="continuation_long_high" if direction > 0 else "continuation_short_low",
                        cut_n=int(emask.sum()),
                        cut_tp=int(base_tp[emask].sum()),
                        cut_net=round(float(cp.sum()), 2) if len(cp) else 0.0,
                        p_ttest=float(pv) if np.isfinite(pv) else np.nan,
                        **fm,
                        delta_net=round(fm["net"] - bm["net"], 2),
                        delta_tp=fm["tp"] - bm["tp"],
                        base_net=bm["net"], base_dd=bm["dd"],
                        base_max_losses=bm["max_losses"],
                        **{f"delta_{y}": round(fyn[y] - byn[y], 2) for y in (2024, 2025, 2026)},
                    ))
            print(f"  {cfg}: done rows={len(rows)} t={time.time()-t0:.1f}s", flush=True)
        del arrays, bars5, sigz, rsi_by_tf
        gc.collect()
        shutil.rmtree(TMP_ROOT / sym, ignore_errors=True)
    pd.DataFrame(base_rows).to_csv(OUT / "rsi_continuation_baselines.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rsi_continuation_backtests.csv", index=False)
    print(f"saved {df.shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
