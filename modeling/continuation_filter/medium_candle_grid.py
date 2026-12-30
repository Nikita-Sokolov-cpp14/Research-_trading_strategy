#!/usr/bin/env python3
"""General medium-candle continuation filter study for all 19 configs (13 pairs).

Filter definition (causal):
  * Build UTC-aligned OHLC bars on timeframe T from 1s data (5m bars carry
    open/high/low/close; higher TFs are resampled from 5m bars).
  * Candle size:
      - include_wicks=0 (body):  |close - open|
      - include_wicks=1 (range): high - low
  * Average candle size = mean size of the previous L candles (excluding the
    current candle).
  * A candle is "medium" if lo * avg_size <= size <= hi * avg_size.
  * Candle direction is close vs open (+1/-1/0).
  * Count consecutive medium candles in the trade direction:
      - for long configs: consecutive medium up candles
      - for short configs: consecutive medium down candles
    A bar that is not medium or has opposite/zero direction resets the streak.
  * Block entry if the streak length at the last TF bar closed by the signal
    decision time D is >= N.

Causal alignment:
  D = ((signal_ts // interval_ms) + 1) * interval_ms
  q = ((D // tf_ms) - 1) * tf_ms   (last bar with close_time <= D)

The baseline signals are the existing causal PFD signals from
out/<SYM>_signals.npz (already including existing live/builtin RSI filters).
Fees: market 16 bps per side (unchanged).

Outputs:
  out/medium_candle_baselines.csv
  out/medium_candle_<SYM>.csv
  out/medium_candle_backtests.csv
  out/medium_candle_summary.csv
"""
from __future__ import annotations

import gc
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))

from generate_portfolio import CONFIGS, GAP  # noqa: E402
from limit_model import simulate_market  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
TMP_ROOT = Path("/tmp/opencode/medium_candle_tmp")
OUT.mkdir(parents=True, exist_ok=True)
TMP_ROOT.mkdir(parents=True, exist_ok=True)

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data")
SYMS = sorted(CONFIGS)
FEE = 16.0
MAX_HOLD = 172_800
DAY_MS = 86_400_000

TFS = [
    ("5m", 300_000),
    ("15m", 900_000),
    ("30m", 1_800_000),
    ("1h", 3_600_000),
    ("2h", 7_200_000),
    ("4h", 14_400_000),
    ("8h", 28_800_000),
    ("1d", 86_400_000),
]
NS = [2, 3, 4, 5, 6, 7, 8]
AVG_WINDOWS = [20, 50]
BANDS = [(0.5, 1.5), (0.75, 1.25), (0.5, 2.0)]
WICK_MODES = [False, True]


def load_symbol(sym: str):
    """Stream 1s file once: create memmap arrays for simulation and 5m OHLC."""
    src = DATA / sym / "aggregate_1s.csv"
    tmp = TMP_ROOT / sym
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    ts_f = (tmp / "ts.bin").open("wb")
    hi_f = (tmp / "high.bin").open("wb")
    lo_f = (tmp / "low.bin").open("wb")
    cl_f = (tmp / "close.bin").open("wb")
    parts = []
    nrows = 0
    reader = pd.read_csv(
        src, sep="\t", usecols=["ts", "open", "high", "low", "close"],
        dtype={"ts": "int64", "open": "float64", "high": "float64",
               "low": "float64", "close": "float64"},
        chunksize=2_000_000, on_bad_lines="skip",
    )
    for i, ch in enumerate(reader, 1):
        if len(ch) == 0:
            continue
        ts = ch["ts"].to_numpy(np.int64)
        op = ch["open"].to_numpy(np.float64)
        hi = ch["high"].to_numpy(np.float64)
        lo = ch["low"].to_numpy(np.float64)
        cl = ch["close"].to_numpy(np.float64)
        ts_f.write(ts.tobytes())
        hi_f.write(hi.tobytes())
        lo_f.write(lo.tobytes())
        cl_f.write(cl.tobytes())
        nrows += len(ts)
        b = (ts // 300_000) * 300_000
        change = np.empty(len(ts), dtype=bool)
        change[0] = True
        if len(ts) > 1:
            np.not_equal(b[1:], b[:-1], out=change[1:])
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], len(ts)]
        parts.append(pd.DataFrame({
            "bucket": b[starts],
            "open": op[starts],
            "high": np.maximum.reduceat(hi, starts),
            "low": np.minimum.reduceat(lo, starts),
            "close": cl[ends - 1],
        }))
        if i % 5 == 0:
            print(f"  {sym} read chunk {i}: rows={nrows:,}", flush=True)
    for f in (ts_f, hi_f, lo_f, cl_f):
        f.close()
    b5 = pd.concat(parts, ignore_index=True).sort_values("bucket", kind="mergesort")
    g = b5.groupby("bucket", sort=True)
    bars5 = pd.DataFrame({
        "bucket": g.close.last().index.to_numpy(np.int64),
        "open": g.open.first().to_numpy(np.float64),
        "high": g.high.max().to_numpy(np.float64),
        "low": g.low.min().to_numpy(np.float64),
        "close": g.close.last().to_numpy(np.float64),
    })
    arrays = {
        "ts": np.memmap(tmp / "ts.bin", dtype=np.int64, mode="r", shape=(nrows,)),
        "high": np.memmap(tmp / "high.bin", dtype=np.float64, mode="r", shape=(nrows,)),
        "low": np.memmap(tmp / "low.bin", dtype=np.float64, mode="r", shape=(nrows,)),
        "close": np.memmap(tmp / "close.bin", dtype=np.float64, mode="r", shape=(nrows,)),
    }
    return arrays, bars5


def resample_ohlc(bars5: pd.DataFrame, tf_ms: int) -> pd.DataFrame:
    if tf_ms == 300_000:
        return bars5.rename(columns={"bucket": "k"})
    tmp = bars5.assign(k=(bars5.bucket // tf_ms) * tf_ms)
    g = tmp.groupby("k", sort=True)
    return pd.DataFrame({
        "k": g.open.first().index.to_numpy(np.int64),
        "open": g.open.first().to_numpy(np.float64),
        "high": g.high.max().to_numpy(np.float64),
        "low": g.low.min().to_numpy(np.float64),
        "close": g.close.last().to_numpy(np.float64),
    })


def run_streak(mask: pd.Series) -> np.ndarray:
    """Consecutive True run length (0 where False)."""
    m = mask.to_numpy(bool)
    out = np.zeros(len(m), dtype=np.int32)
    if len(m) == 0:
        return out
    # vectorized grouping by resets
    grp = np.cumsum(~m)
    # cumsum within group only for True values
    tmp = pd.Series(m.astype(np.int32)).groupby(grp).cumsum().to_numpy()
    out[m] = tmp[m]
    return out


def streak_features(bar: pd.DataFrame, wick: bool, L: int, lo: float, hi: float):
    op = bar["open"].to_numpy(float)
    hi_p = bar["high"].to_numpy(float)
    lo_p = bar["low"].to_numpy(float)
    cl = bar["close"].to_numpy(float)
    if wick:
        size = hi_p - lo_p
    else:
        size = np.abs(cl - op)
    s = pd.Series(size, dtype=float)
    avg = s.rolling(L, min_periods=L).mean().shift(1).to_numpy(float)
    med = np.isfinite(avg) & (avg > 0.0) & (size >= lo * avg) & (size <= hi * avg)
    direction = np.where(cl > op, 1, np.where(cl < op, -1, 0))
    up = pd.Series(med & (direction > 0))
    dn = pd.Series(med & (direction < 0))
    return run_streak(up), run_streak(dn)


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
        n=len(x),
        tp=int((x.exit_type == "tp").sum()),
        sl=int((x.exit_type == "sl").sum()),
        timeout=int((x.exit_type == "timeout").sum()),
        win=int((p > 0).sum()),
        net=round(float(p.sum()), 2),
        dd=round(dd, 2),
        max_losses=int(best),
    )


def year_net(t: pd.DataFrame) -> dict[int, float]:
    if t.empty:
        return {2024: 0.0, 2025: 0.0, 2026: 0.0}
    y = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
    return {yr: round(float(t.loc[y == yr, "pnl_pct"].sum()), 2)
            for yr in (2024, 2025, 2026)}


def map_causal(ts: np.ndarray, interval_ms: int, keys: np.ndarray,
               vals: np.ndarray, tf_ms: int) -> np.ndarray:
    D = ((ts // interval_ms) + 1) * interval_ms
    q = ((D // tf_ms) - 1) * tf_ms
    idx = np.searchsorted(keys, q, side="left")
    ok = (idx < len(keys)) & (keys[np.clip(idx, 0, len(keys) - 1)] == q)
    out = np.zeros(len(ts), dtype=np.int32)
    out[ok] = vals[idx[ok]]
    return out


def process_symbol(sym: str, t0: float):
    print(f"\n=== {sym}: loading 1s ===", flush=True)
    arrays, bars5 = load_symbol(sym)
    print(f"  {sym}: loaded bars5={len(bars5)} in {time.time()-t0:.1f}s", flush=True)
    gap_pos = np.flatnonzero(np.diff(np.asarray(arrays["ts"])) > GAP * 1000)
    bars_by_tf = {}
    for label, tf_ms in TFS:
        bars_by_tf[label] = resample_ohlc(bars5, tf_ms)
    sigz = np.load(OUT / f"{sym}_signals.npz")
    rows = []
    base_rows = []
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
        # map baseline trades to indices in signal array
        base_idx = np.searchsorted(s_ts, base.entry_ts.to_numpy(np.int64), side="left")
        if len(base_idx):
            okidx = (base_idx < len(s_ts))
            assert okidx.all() and (s_ts[base_idx] == base.entry_ts.to_numpy(np.int64)).all()
        base_pnl = base.pnl_pct.to_numpy(float)
        base_exit_tp = (base.exit_type.to_numpy() == "tp")
        print(f"  {sym} {cfg}: baseline n={len(base)} net={bm['net']:+.2f} "
              f"signals={len(s_ts)}", flush=True)

        for tf_label, tf_ms in TFS:
            bar = bars_by_tf[tf_label]
            keys = bar["k"].to_numpy(np.int64)
            for wick in WICK_MODES:
                size_mode = "range" if wick else "body"
                for L in AVG_WINDOWS:
                    for band_lo, band_hi in BANDS:
                        up_streak, dn_streak = streak_features(bar, wick, L, band_lo, band_hi)
                        raw = up_streak if direction > 0 else dn_streak
                        vals = map_causal(s_ts, interval_ms, keys, raw, tf_ms)
                        ev_vals = vals[base_idx] if len(base_idx) else np.array([], dtype=np.int32)
                        for N in NS:
                            mask = vals >= N
                            emask = ev_vals >= N
                            if mask.any():
                                t = simulate_market(
                                    s_ts[~mask], s_dir[~mask], s_px[~mask],
                                    arrays, gap_pos, fee=FEE, tp=float(c["tp"]),
                                    sl=float(c["sl"]), max_hold=MAX_HOLD)
                                fm = metrics(t)
                                fyn = year_net(t)
                            else:
                                fm = bm
                                fyn = byn
                            # event stats on baseline trades
                            ex_mask = emask
                            keep_mask = ~emask
                            ex = base[ex_mask]
                            kp = base[keep_mask]
                            cp = base_pnl[ex_mask]
                            kpp = base_pnl[keep_mask]
                            if len(cp) >= 2 and len(kpp) >= 2:
                                pv = stats.ttest_ind(cp, kpp, equal_var=False,
                                                     alternative="less").pvalue
                            else:
                                pv = np.nan
                            rows.append(dict(
                                symbol=sym, config=cfg, direction=c["direction"],
                                interval_sec=int(c["interval"]),
                                tf=tf_label, tf_ms=tf_ms,
                                include_wicks=int(wick), size_mode=size_mode,
                                avg_window=L, band_lo=band_lo, band_hi=band_hi,
                                n_consecutive=N,
                                cut_n=int(ex_mask.sum()),
                                cut_tp=int(base_exit_tp[ex_mask].sum()),
                                cut_net=round(float(cp.sum()), 2) if len(cp) else 0.0,
                                p_ttest=float(pv) if np.isfinite(pv) else np.nan,
                                **fm,
                                delta_net=round(fm["net"] - bm["net"], 2),
                                delta_tp=fm["tp"] - bm["tp"],
                                base_net=bm["net"], base_dd=bm["dd"],
                                base_max_losses=bm["max_losses"],
                                **{f"delta_{y}": round(fyn[y] - byn[y], 2)
                                   for y in (2024, 2025, 2026)},
                            ))
            print(f"  {sym} {cfg} {tf_label}: rows={len(rows)} "
                  f"t={time.time()-t0:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"medium_candle_{sym}.csv", index=False)
    del arrays, bars5, bars_by_tf, sigz
    gc.collect()
    shutil.rmtree(TMP_ROOT / sym, ignore_errors=True)
    return base_rows


def main():
    t0 = time.time()
    all_base = []
    for sym in SYMS:
        all_base.extend(process_symbol(sym, t0))
        pd.DataFrame(all_base).to_csv(OUT / "medium_candle_baselines.csv", index=False)
    pd.DataFrame(all_base).to_csv(OUT / "medium_candle_baselines.csv", index=False)
    frames = [pd.read_csv(OUT / f"medium_candle_{s}.csv") for s in SYMS]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "medium_candle_backtests.csv", index=False)
    print(f"saved backtests {df.shape} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
