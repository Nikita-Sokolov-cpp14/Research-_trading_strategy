#!/usr/bin/env python3
"""Prepare JUP/OP/DOGE datasets for continuation-entry (far-move) filter study.

Fresh data through 2026-12-24 23:59 UTC. Current configs include existing
extraRsi counter-trend filters from symbols/*.ini.

Outputs in modeling/continuation_filter/out/:
  baseline_trades.csv          current live baseline trades per config
  <SYM>_signal_features.csv    RSI / return / stretch / Bollinger / range / streak
  <SYM>_signals.npz           surviving signal timestamps/dir/px per config
  <SYM>_baseline_trades.csv
"""
from __future__ import annotations

import configparser
import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))
sys.path.insert(0, str(ROOT / "modeling/trend_filter"))

from generate_portfolio import (  # noqa: E402
    CONFIGS, GAP, bars15, compute_pfd_components, compute_regime_features,
    compute_signals_from_components, mask_ts, regime_intervals,
)
from limit_model import simulate_market  # noqa: E402
import analyze_all as tfa  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
SYMS = [
    "1000PEPEUSDT", "ADAUSDT", "BCHUSDT", "BTCUSDT", "DOGEUSDT",
    "DOTUSDT", "ETHUSDT", "JUPUSDT", "MNTUSDT", "NEARUSDT",
    "OPUSDT", "XRPUSDT", "ZROUSDT",
]
FEE = 16.0
MAX_HOLD = 172_800
FILTER_SECTIONS = {
    ("BTCUSDT", "BTC_F1t3"): "PFD_F1T3_FLAT",
    ("DOGEUSDT", "DOGE_S1"): "PFD_S1_TP8",
    ("JUPUSDT", "JUP_SC2"): "PFD_SC2_SHORT",
    ("MNTUSDT", "MNT_FL1"): "PFD_FL1_FLAT",
    ("XRPUSDT", "XRP_XC4"): "PFD_XC4_LONG",
}
TF_LABEL = {tf_ms: label for label, tf_ms in tfa.TFS}
TF_SET = [
    ("5m", 300_000), ("15m", 900_000), ("30m", 1_800_000), ("1h", 3_600_000),
    ("2h", 7_200_000), ("4h", 14_400_000), ("8h", 28_800_000), ("1d", 86_400_000),
]
RET_HORIZONS_MIN = [15, 30, 60, 120, 240, 480, 720, 1440, 2880, 4320, 10080]
RANGE_WINDOWS_MIN = [60, 240, 720, 1440, 4320, 10080]
STRETCH_TFS = ["5m", "15m", "30m", "1h", "2h", "4h", "8h", "1d"]
STRETCH_EMAS = [20, 50]
BOLL_TFS = ["15m", "30m", "1h", "2h", "4h", "1d"]
BOLL_N = [20, 50]
STREAK_TFS = ["5m", "15m", "30m", "1h"]


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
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


def read_extra_filters() -> dict[tuple[str, str], dict]:
    out = {}
    for (sym, cfg), sec in FILTER_SECTIONS.items():
        cp = configparser.ConfigParser(comment_prefixes=("#",),
                                       inline_comment_prefixes=None,
                                       interpolation=None)
        cp.read(ROOT / "symbols" / f"{sym}.ini", encoding="utf-8")
        s = cp[sec]
        if s.get("extraRsiEnabled", "0") != "1":
            continue
        out[(sym, cfg)] = dict(
            period=int(s.get("extraRsiPeriod", "14")),
            timeframe_ms=int(s["extraRsiTimeframeMs"]),
            threshold=float(s["extraRsiThreshold"]),
            comparison=s["extraRsiComparison"].strip(),
            block_direction=s["extraRsiBlockDirection"].strip(),
        )
    return out


def build_5m_ohlc(arrays) -> pd.DataFrame:
    ts_all = arrays["ts"]
    high_all = arrays["high"]
    low_all = arrays["low"]
    close_all = arrays["close"]
    n = len(ts_all)
    parts = []
    for start in range(0, n, 2_000_000):
        end = min(start + 2_000_000, n)
        ts = np.asarray(ts_all[start:end], dtype=np.int64)
        bucket = (ts // 300_000) * 300_000
        change = np.empty(len(ts), dtype=bool)
        change[0] = True
        if len(ts) > 1:
            np.not_equal(bucket[1:], bucket[:-1], out=change[1:])
        starts = np.flatnonzero(change)
        ends = np.r_[starts[1:], len(ts)]
        parts.append(pd.DataFrame({
            "bucket": bucket[starts],
            "high": np.maximum.reduceat(np.asarray(high_all[start:end], dtype=float), starts),
            "low": np.minimum.reduceat(np.asarray(low_all[start:end], dtype=float), starts),
            "close": np.asarray(close_all[start:end], dtype=float)[ends - 1],
        }))
    b = pd.concat(parts, ignore_index=True).sort_values("bucket", kind="mergesort")
    g = b.groupby("bucket", sort=True)
    return pd.DataFrame({
        "bucket": g.close.last().index.to_numpy(np.int64),
        "high": g.high.max().to_numpy(float),
        "low": g.low.min().to_numpy(float),
        "close": g.close.last().to_numpy(float),
    })


def resample_ohlc(bars5: pd.DataFrame, tf_ms: int) -> pd.DataFrame:
    if tf_ms == 300_000:
        return bars5.assign(k=bars5.bucket)[["k", "high", "low", "close"]]
    tmp = bars5.assign(k=(bars5.bucket // tf_ms) * tf_ms)
    g = tmp.groupby("k", sort=True)
    return g.agg(high=("high", "max"), low=("low", "min"),
                 close=("close", "last")).reset_index()


def atr14(df: pd.DataFrame) -> pd.Series:
    prev = df.close.shift(1)
    tr = pd.concat([
        df.high - df.low,
        (df.high - prev).abs(),
        (df.low - prev).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()


def _run_streak(sign: pd.Series) -> pd.Series:
    # length of consecutive +1 / -1 runs, zero elsewhere
    out = pd.Series(0.0, index=sign.index)
    cur = 0
    prev = 0
    vals = sign.to_numpy()
    for i, v in enumerate(vals):
        if v == 0:
            cur = 0
        elif v == prev:
            cur += 1
        else:
            cur = 1
        out.iloc[i] = float(cur) if v != 0 else 0.0
        prev = v
    return out


def build_feature_tables(bars5: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return feature name -> (bar keys, values) on complete bar grid."""
    feats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1) returns over horizons on 5m grid
    c5 = bars5.close.astype(float)
    keys5 = bars5.bucket.to_numpy(np.int64)
    for hmin in RET_HORIZONS_MIN:
        n = max(int(round(hmin / 5)), 1)
        val = (c5 / c5.shift(n) - 1).to_numpy(float)
        feats[f"ret_{hmin}m"] = (keys5, val)

    # 2) RSI14 on multiple TFs + 3) stretch/ATR & percent, Bollinger z, streaks
    for name, tf_ms in TF_SET:
        b = resample_ohlc(bars5, tf_ms)
        k = b.k.to_numpy(np.int64)
        c = b.close.astype(float)
        feats[f"rsi14_{name}"] = (k, rsi(c, 14).to_numpy(float))
        if name in STRETCH_TFS:
            a = atr14(b)
            for span in STRETCH_EMAS:
                e = c.ewm(span=span, adjust=False).mean()
                feats[f"atr_stretch_{name}_ema{span}"] = (
                    k, ((c - e) / a.replace(0, np.nan)).to_numpy(float))
                feats[f"pct_stretch_{name}_ema{span}"] = (
                    k, (c / e - 1).to_numpy(float))
        if name in BOLL_TFS:
            for n in BOLL_N:
                ma = c.rolling(n).mean()
                sd = c.rolling(n).std(ddof=1)
                feats[f"boll_z_{name}_n{n}"] = (
                    k, ((c - ma) / sd.replace(0, np.nan)).to_numpy(float))
        if name in STREAK_TFS:
            d = c.diff()
            sign = pd.Series(np.where(d > 0, 1, np.where(d < 0, -1, 0)), index=c.index)
            feats[f"streak_up_{name}"] = (k, _run_streak(sign).to_numpy(float))
            feats[f"streak_dn_{name}"] = (k, _run_streak(-sign).to_numpy(float))

    # 4) runup / drawdown / range position on 5m high/low/close
    h5 = bars5.high.astype(float)
    l5 = bars5.low.astype(float)
    for wmin in RANGE_WINDOWS_MIN:
        n = max(int(round(wmin / 5)), 1)
        hi = h5.rolling(n, min_periods=n).max()
        lo = l5.rolling(n, min_periods=n).min()
        feats[f"runup_{wmin}m"] = (keys5, (c5 / lo - 1).to_numpy(float))
        feats[f"drawdown_{wmin}m"] = (keys5, (c5 / hi - 1).to_numpy(float))
        rng = (c5 - lo) / (hi - lo).replace(0, np.nan)
        feats[f"range_pos_{wmin}m"] = (keys5, rng.to_numpy(float))
    return feats


def decision_time_ms(ts_arr: np.ndarray, interval_ms: int) -> np.ndarray:
    """Signal decision time = end of the interval bucket containing close_last_ts."""
    return ((np.asarray(ts_arr, dtype=np.int64) // interval_ms) + 1) * interval_ms


def map_feature(ts_arr: np.ndarray, keys: np.ndarray, vals: np.ndarray,
                tf_ms: int, interval_ms: int) -> np.ndarray:
    """Strictly causal decision-time mapping.

    A bar with bucket key k covers [k, k + tf_ms) and is closed at k + tf_ms.
    For a signal from interval [B, B + interval_ms), decision time is D =
    B + interval_ms.  Only bars with k + tf_ms <= D are usable; the latest
    usable bar key is q = ((D // tf_ms) - 1) * tf_ms.
    """
    dec = decision_time_ms(ts_arr, interval_ms)
    q = ((dec // tf_ms) - 1) * tf_ms
    idx = np.searchsorted(keys, q, side="left")
    ok = (idx < len(keys)) & (keys[np.clip(idx, 0, len(keys) - 1)] == q)
    out = np.full(len(ts_arr), np.nan)
    out[ok] = vals[idx[ok]]
    return out


def feature_tf_ms(name: str) -> int:
    # ret_* is on 5m grid; range metrics on 5m grid; others suffix
    if name.startswith("ret_") or name.startswith(("runup_", "drawdown_", "range_pos_")):
        return 300_000
    for label, ms in TF_SET:
        if name.endswith(f"_{label}") or f"_{label}_" in name:
            return ms
    raise KeyError(name)


def main() -> None:
    filters = read_extra_filters()
    print("extra filters:", filters, flush=True)
    all_base = []
    t0 = time.time()
    for sym in SYMS:
        intervals = sorted({int(c["interval"]) for c in CONFIGS[sym]})
        arrays, intdfs, bars5_close = tfa.build_symbol_data(sym, intervals)
        bars5 = build_5m_ohlc(arrays)
        print(f"\n{sym}: bars5={len(bars5)} build features...", flush=True)
        feats = build_feature_tables(bars5)
        print(f"{sym}: {len(feats)} features, {time.time()-t0:.1f}s", flush=True)

        comps, regs = {}, {}
        signal_store = {}
        base_frames = []
        for c in CONFIGS[sym]:
            cfg = c["name"]
            interval = int(c["interval"])
            dint = intdfs[interval]
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(float)
            key = (interval, int(c["w"]))
            if key not in comps:
                comps[key] = compute_pfd_components(dint, int(c["w"]), "vwap", max_gap_sec=GAP)
                regs[key] = compute_regime_features(
                    dint, comps[key], price_source="vwap", autocorr_window=0,
                    vol_window=0, max_gap_sec=GAP)
            comp, reg = comps[key], regs[key]
            sig = compute_signals_from_components(
                dint, comp, float(c["sigma"]), signal_mode=c["mode"],
                confirm_intervals=int(c["conf"]), trend_ema_span=0,
                trend_filter_mode="aligned", direction=c["direction"],
                pz_weight=float(c["pz"]), intz_weight=float(c["intz"]),
                trend_prices=dint["vwap_last"].to_numpy(float),
                trend_strength_min=0.0, autocorr_window=0,
                autocorr_mode="follow", autocorr_threshold=0.0,
                autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
                vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"),
                vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                vol24=reg.get("vol24"), vol1h=reg.get("vol1h"),
                volspike=reg.get("volspike"))
            interval_ms = interval * 1000
            rsi_filter = c.get("rsi")
            if isinstance(rsi_filter, str) and rsi_filter:
                minutes = 15 if c["rsi_tf"] == "15m" else 5
                label = f"{minutes}m"
                rv = map_feature(ts, *feats[f"rsi14_{label}"],
                                 minutes * 60_000, interval_ms)
                m = np.isfinite(rv) & ((rv > 50) if rsi_filter == ">" else (rv < 50))
                sig = np.where(m, sig, 0)
            if (sym, cfg) in filters:
                f = filters[(sym, cfg)]
                if f["block_direction"] == c["direction"]:
                    if f["period"] != 14:
                        raise NotImplementedError("only extraRsiPeriod=14 is built")
                    label = TF_LABEL[f["timeframe_ms"]]
                    rv = map_feature(ts, *feats[f"rsi14_{label}"],
                                     f["timeframe_ms"], interval_ms)
                    if f["comparison"] == "<":
                        block = np.isfinite(rv) & (rv < f["threshold"])
                    else:
                        block = np.isfinite(rv) & (rv > f["threshold"])
                    sig = np.where(block, 0, sig)
            sig = np.where(mask_ts(ts, regime_intervals(sym, c["regime"])), sig, 0)
            nz = sig != 0
            s_ts, s_dir, s_px = ts[nz], sig[nz].astype(np.int8), px[nz]
            signal_store[f"{cfg}_ts"] = s_ts
            signal_store[f"{cfg}_dir"] = s_dir
            signal_store[f"{cfg}_px"] = s_px
            base = simulate_market(s_ts, s_dir, s_px, arrays, np.flatnonzero(
                np.diff(np.asarray(arrays["ts"])) > GAP * 1000),
                fee=FEE, tp=float(c["tp"]), sl=float(c["sl"]), max_hold=MAX_HOLD)
            base.insert(0, "config", cfg)
            base.insert(1, "symbol", sym)
            base.insert(2, "regime", c["regime"])
            base.insert(3, "weight", float(c["weight"]))
            base_frames.append(base)
            print(f"  {sym} {cfg}: signals={len(s_ts)} trades={len(base)} "
                  f"net={base.pnl_pct.sum():+.2f}", flush=True)
        np.savez_compressed(OUT / f"{sym}_signals.npz", **signal_store)
        base_all = pd.concat(base_frames, ignore_index=True)
        base_all.to_csv(OUT / f"{sym}_baseline_trades.csv", index=False)
        all_base.append(base_all)

        sf_frames = []
        for c in CONFIGS[sym]:
            cfg = c["name"]
            interval_ms = int(c["interval"]) * 1000
            ts_cfg = signal_store[f"{cfg}_ts"]
            d = {
                "config": cfg,
                "ts": ts_cfg,
                "decision_ts": decision_time_ms(ts_cfg, interval_ms),
            }
            for fname, (keys, vals) in feats.items():
                d[fname] = map_feature(ts_cfg, keys, vals,
                                       feature_tf_ms(fname), interval_ms)
            sf_frames.append(pd.DataFrame(d))
        sf = pd.concat(sf_frames, ignore_index=True)
        sf.to_csv(OUT / f"{sym}_signal_features.csv", index=False)
        print(f"{sym}: saved {len(sf)} signal rows x {sf.shape[1]-4} features",
              flush=True)

        del arrays, intdfs, bars5_close, bars5, feats, comps, regs
        gc.collect()
        shutil.rmtree(tfa.TMP_ROOT / sym, ignore_errors=True)

    pd.concat(all_base, ignore_index=True).to_csv(OUT / "baseline_trades.csv", index=False)
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
