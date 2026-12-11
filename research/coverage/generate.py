#!/usr/bin/env python3
"""Generate full-history trades for the coverage study.

Each symbol is split into monthly parquet slices (one symbol at a time, slices
deleted afterwards), then the PFD pipeline is run per month with 5-day warm-up
and 3-day tail.  Trades are kept by entry month.

Usage:
    PYTHONPATH=. python3 research/coverage/generate.py BTCUSDT
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data")
OUT = Path("/tmp/opencode/coverage")
SLICES = OUT / "slices"
DAY_MS = 86_400_000
GAP = 3600
FEE = 16.0
COLS = ["ts", "high", "low", "close", "buy_vol", "sell_vol", "vwap"]

CONFIGS = {
    "BTCUSDT": [
        dict(name="BTC_F1t3", direction="long", interval=300, w=360, sigma=2.0,
             mode="momentum", pz=0.0, intz=1.0, conf=0, tp=0.03, sl=0.0075,
             rsi=None, rsi_tf=None),
        dict(name="BTC_S1", direction="short", interval=300, w=60, sigma=2.0,
             mode="momentum", pz=1.0, intz=1.0, conf=1, tp=0.03, sl=0.0075,
             rsi="<", rsi_tf="15m"),
    ],
    "ETHUSDT": [
        dict(name="ETH_V5_tp7", direction="short", interval=60, w=180, sigma=3.0,
             mode="reversal", pz=0.0, intz=1.0, conf=1, tp=0.07, sl=0.005,
             rsi="<", rsi_tf="15m"),
    ],
    "DOGEUSDT": [
        dict(name="DOGE_R1", direction="long", interval=300, w=60, sigma=2.0,
             mode="momentum", pz=1.0, intz=0.0, conf=0, tp=0.03, sl=0.0075,
             rsi=None, rsi_tf=None),
        dict(name="DOGE_S1", direction="short", interval=300, w=180, sigma=1.5,
             mode="reversal", pz=1.0, intz=1.0, conf=1, tp=0.08, sl=0.0075,
             rsi=None, rsi_tf=None),
    ],
    "MNTUSDT": [
        dict(name="MNT_FL1", direction="long", interval=60, w=60, sigma=3.0,
             mode="momentum", pz=1.0, intz=1.0, conf=0, tp=0.03, sl=0.0075,
             rsi=">", rsi_tf="5m"),
        dict(name="MNT_RB3", direction="long", interval=60, w=60, sigma=3.0,
             mode="momentum", pz=1.0, intz=0.0, conf=1, tp=0.02, sl=0.00625,
             rsi=">", rsi_tf="5m"),
    ],
    "OPUSDT": [
        dict(name="OP_FS1", direction="short", interval=300, w=60, sigma=2.5,
             mode="momentum", pz=1.0, intz=1.0, conf=0, tp=0.04, sl=0.0075,
             rsi=None, rsi_tf=None),
        dict(name="OP_RS1", direction="short", interval=60, w=180, sigma=2.0,
             mode="momentum", pz=1.0, intz=0.0, conf=0, tp=0.06, sl=0.0075,
             rsi=None, rsi_tf=None),
    ],
    "1000PEPEUSDT": [
        dict(name="PEPE_F1", direction="short", interval=300, w=60, sigma=2.0,
             mode="reversal", pz=0.0, intz=1.0, conf=0, tp=0.06, sl=0.0075,
             rsi=">", rsi_tf="15m"),
    ],
}


def month_keys(ts: np.ndarray) -> np.ndarray:
    days = ts // DAY_MS
    lo, hi = int(days.min()), int(days.max())
    table = pd.to_datetime(np.arange(lo, hi + 1) * DAY_MS, unit="ms", utc=True)
    keys = table.strftime("%Y-%m").to_numpy()
    return keys[days - lo]


def build_slices(symbol: str) -> Path:
    src = DATA / symbol / "aggregate_1s.csv"
    out = SLICES / symbol
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    reader = pd.read_csv(src, sep="\t", usecols=COLS, dtype={"ts": "int64"},
                         chunksize=4_000_000, on_bad_lines="skip")
    for i, chunk in enumerate(reader, start=1):
        keys = month_keys(chunk.ts.to_numpy(np.int64))
        for key in np.unique(keys):
            chunk.loc[keys == key].to_parquet(
                out / f"{key}.part{i:02d}.parquet", index=False, compression="zstd")
        total += len(chunk)
        print(f"{symbol} chunk {i}: {len(chunk):,} total={total:,}", flush=True)
    for month in sorted({p.name.split(".")[0] for p in out.glob("*.part*.parquet")}):
        parts = [pd.read_parquet(p) for p in sorted(out.glob(f"{month}.part*.parquet"))]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates("ts", keep="last")
        merged = merged.sort_values("ts").reset_index(drop=True)
        merged.to_parquet(out / f"{month}.parquet", index=False, compression="zstd")
        for p in out.glob(f"{month}.part*.parquet"):
            p.unlink()
    print(f"{symbol}: slices ready ({total:,} rows)", flush=True)
    return out


def bounds(month: str) -> tuple[int, int]:
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    return int(start.value // 1_000_000), int(end.value // 1_000_000) - 1


def load_window(sym_dir: Path, month: str) -> pd.DataFrame:
    s, e = bounds(month)
    lo, hi = s - 5 * DAY_MS, e + 3 * DAY_MS
    parts = []
    for f in sorted(sym_dir.glob("*.parquet")):
        df = pd.read_parquet(f)
        if df.empty or df.ts.iloc[-1] < lo or df.ts.iloc[0] > hi:
            continue
        parts.append(df[(df.ts >= lo) & (df.ts <= hi)])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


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


def bars15(df: pd.DataFrame, minutes: int) -> tuple[np.ndarray, np.ndarray]:
    step = minutes * 60_000
    b = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": b, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    return g.ts.first().index.to_numpy(np.int64), rsi_wilder(pd.Series(g.close.last().to_numpy())).to_numpy()


def run_symbol(symbol: str) -> None:
    sym_dir = build_slices(symbol)
    configs = CONFIGS[symbol]
    months = sorted(p.stem for p in sym_dir.glob("*.parquet"))
    rows = []
    for month in months:
        df = load_window(sym_dir, month)
        if df.empty:
            continue
        s, e = bounds(month)
        arrays = df_to_arrays(df)
        bars = {m: bars15(df, m) for m in (5, 15)}
        for interval, grp in pd.DataFrame(configs).groupby("interval"):
            dint = aggregate_intervals(df, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(float)
            comp_cache = {}
            sig_cache = {}
            for c in grp.to_dict("records"):
                wkey = int(c["w"])
                if wkey not in comp_cache:
                    comp = compute_pfd_components(dint, wkey, "vwap", max_gap_sec=GAP)
                    reg = compute_regime_features(dint, comp, price_source="vwap",
                                                  autocorr_window=0, vol_window=0,
                                                  max_gap_sec=GAP)
                    comp_cache[wkey] = (comp, reg)
                comp, reg = comp_cache[wkey]
                sk = (wkey, float(c["sigma"]), c["mode"], float(c["pz"]),
                      float(c["intz"]), int(c["conf"]), c["direction"])
                if sk not in sig_cache:
                    sig_cache[sk] = compute_signals_from_components(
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
                signal = sig_cache[sk]
                if c.get("rsi"):
                    minutes = 15 if c["rsi_tf"] == "15m" else 5
                    bt, bv = bars[minutes]
                    ct = bt + minutes * 60_000
                    idx = np.searchsorted(ct, ts, side="right") - 1
                    val = np.full(len(ts), np.nan)
                    ok = idx >= 0
                    val[ok] = bv[idx[ok]]
                    mask = np.isfinite(val) & ((val > 50) if c["rsi"] == ">" else (val < 50))
                    signal = np.where(mask, signal, 0)
                res = run_backtest(ts, signal.astype(np.int8), px, arrays,
                                   float(c["tp"]), float(c["sl"]), 172800,
                                   FEE, True, start_ts=s, end_ts=e + 3 * DAY_MS,
                                   max_gap_sec=GAP)
                t = res.to_frame()
                if t.empty:
                    continue
                t = t[t.entry_ts <= e].copy()
                if t.empty:
                    continue
                t["config"] = c["name"]
                t["symbol"] = symbol
                rows.append(t)
        print(f"{symbol} {month}: {len(df):,} rows", flush=True)
    trades = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    trades.to_csv(OUT / f"{symbol}_trades.csv", index=False)
    print(f"{symbol}: {len(trades)} trades saved")
    shutil.rmtree(sym_dir)


if __name__ == "__main__":
    run_symbol(sys.argv[1])
