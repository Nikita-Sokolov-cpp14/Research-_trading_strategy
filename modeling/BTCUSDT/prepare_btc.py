#!/usr/bin/env python3
"""Prepare BTCUSDT 1s arrays and entry signals for the limit-order study.

Saves to /tmp/opencode/modeling_btc:
  ts.npy, high.npy, low.npy, close.npy  -- 1s bars (read-only in the simulator)
  signals.npz                           -- non-zero signals per config
  meta.json                             -- period, counts, tick size

Signals are generated exactly as in the working research configs:
  * BTC_F1t3: flat regime, 300s/W360/sigma2 momentum p0i1c0 long, no RSI
  * BTC_S1:   short regime, 300s/W60/sigma2 momentum p1i1c1 short, RSI<50 15m
Each signal is masked to its own regime before saving.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv")
OUT = Path("/tmp/opencode/modeling_btc")
REGIME = ROOT / "research/BTCUSDT/out/regime_lsfb/regime_periods_ema_20_100_c3.csv"
GAP = 3600
INTERVAL = 300

CONFIGS = {
    "BTC_F1t3": dict(regime="flat", direction="long", w=360, sigma=2.0,
                     mode="momentum", pz=0.0, intz=1.0, conf=0,
                     rsi=None, rsi_tf=None),
    "BTC_S1": dict(regime="short", direction="short", w=60, sigma=2.0,
                   mode="momentum", pz=1.0, intz=1.0, conf=1,
                   rsi="<", rsi_tf="15m"),
}


def regime_intervals(regime: str) -> list[tuple[int, int]]:
    d = pd.read_csv(REGIME, parse_dates=["start", "end"])
    d = d[d.regime == regime]
    out = []
    for r in d.itertuples():
        s = int(pd.Timestamp(r.start, tz="UTC").value // 1_000_000)
        e = int((pd.Timestamp(r.end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        out.append((s, e))
    return sorted(out)


def mask_ts(ts: np.ndarray, ints: list[tuple[int, int]]) -> np.ndarray:
    st = np.array([s for s, _ in ints], dtype=np.int64)
    en = np.array([e for _, e in ints], dtype=np.int64)
    idx = np.searchsorted(st, ts, side="right") - 1
    ok = idx >= 0
    ok[ok] &= ts[ok] <= en[idx[ok]]
    return ok


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    d = close.diff()
    g = d.clip(lower=0)
    l = (-d).clip(lower=0)
    ag = g.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = l.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def bars_rsi(df: pd.DataFrame, minutes: int) -> tuple[np.ndarray, np.ndarray]:
    step = minutes * 60_000
    b = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": b, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    ts = g.ts.first().index.to_numpy(np.int64) + minutes * 60_000
    return ts, rsi_wilder(pd.Series(g.close.last().to_numpy())).to_numpy()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("loading", DATA, flush=True)
    df = load_aggregated_1s(DATA)
    print(f"rows={len(df):,} {df.ts.min()}..{df.ts.max()}", flush=True)

    ts1 = df["ts"].to_numpy(np.int64, copy=True)
    np.save(OUT / "ts.npy", ts1)
    np.save(OUT / "high.npy", df["high"].to_numpy(np.float64, copy=True))
    np.save(OUT / "low.npy", df["low"].to_numpy(np.float64, copy=True))
    np.save(OUT / "close.npy", df["close"].to_numpy(np.float64, copy=True))

    dint = aggregate_intervals(df, INTERVAL)
    sig_ts = dint["close_last_ts"].to_numpy(np.int64)
    sig_px = dint["close_last"].to_numpy(float)
    print(f"intervals={len(dint):,}", flush=True)

    bars15 = bars_rsi(df, 15)
    comp_cache: dict[int, object] = {}
    reg_cache: dict[int, object] = {}
    signals = {}
    for name, c in CONFIGS.items():
        w = int(c["w"])
        if w not in comp_cache:
            comp_cache[w] = compute_pfd_components(dint, w, "vwap", max_gap_sec=GAP)
            reg_cache[w] = compute_regime_features(dint, comp_cache[w], price_source="vwap",
                                                    autocorr_window=0, vol_window=0,
                                                    max_gap_sec=GAP)
        comp = comp_cache[w]
        reg = reg_cache[w]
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
            vol24=reg.get("vol24"), vol1h=reg.get("vol1h"), volspike=reg.get("volspike"))
        if c.get("rsi") == "<":
            bt, bv = bars15
            idx = np.searchsorted(bt, sig_ts, side="right") - 1
            val = np.full(len(sig_ts), np.nan)
            ok = idx >= 0
            val[ok] = bv[idx[ok]]
            m = np.isfinite(val) & (val < 50)
            sig = np.where(m, sig, 0)
        m = mask_ts(sig_ts, regime_intervals(c["regime"]))
        sig = np.where(m, sig, 0)
        nz = sig != 0
        signals[name] = dict(ts=sig_ts[nz], dir=sig[nz].astype(np.int8), px=sig_px[nz])
        print(f"{name}: signals={int(nz.sum()):,}", flush=True)

    np.savez(OUT / "signals.npz", **{f"{k}_{f}": signals[k][f]
                                     for k in signals for f in ("ts", "dir", "px")})
    meta = {
        "tick_size": 0.1,
        "interval_sec": INTERVAL,
        "rows_1s": int(len(df)),
        "data_start": str(pd.Timestamp(int(ts1.min()), unit="ms", tz="UTC")),
        "data_end": str(pd.Timestamp(int(ts1.max()), unit="ms", tz="UTC")),
        "signals": {k: int(len(v["ts"])) for k, v in signals.items()},
        "configs": CONFIGS,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(meta, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
