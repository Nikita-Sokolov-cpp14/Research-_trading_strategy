#!/usr/bin/env python3
"""Trend-filter study across all 13 working pairs / 19 configs.

For every config we test "do not enter against a strong opposite trend" using
causal RSI14 on multiple timeframes: 5m, 15m, 30m, 1h, 2h, 4h, 8h, 1d.

Long entries:  cut if RSI14 < 25/30/35/40 (strong down trend).
Short entries: cut if RSI14 > 60/65/70/75 (strong up trend).

Two views:
  1) event study on baseline trades (frequency, outcomes, Welch/Mann-Whitney);
  2) proper filtered backtest by re-running `simulate_market` on filtered
     signals (handles one-position blocking and replacement entries).

The 1s data are streamed in chunks and stored as temporary memory-mapped
arrays, so large files (BTC/ETH/XRP) do not exhaust RAM.

Per-symbol outputs go to modeling/trend_filter/out/; combined outputs:
  modeling/trend_filter/events_all.csv
  modeling/trend_filter/backtests_all.csv
  modeling/trend_filter/baseline_trades.csv

Usage:
  PYTHONPATH=. python3 modeling/trend_filter/analyze_all.py
  PYTHONPATH=. python3 modeling/trend_filter/analyze_all.py BTCUSDT MNTUSDT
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))

from generate_portfolio import (  # noqa: E402
    CONFIGS, GAP, bars15, compute_pfd_components, compute_regime_features,
    compute_signals_from_components, mask_ts, regime_intervals,
)
from limit_model import simulate_market  # noqa: E402
from pfd_optimizer.pfd_indicator import aggregate_intervals  # noqa: E402

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data")
OUT = Path(__file__).resolve().parent
PER_SYM = OUT / "out"
PER_SYM.mkdir(parents=True, exist_ok=True)
TMP_ROOT = Path("/tmp/opencode/trend_filter_tmp")
TMP_ROOT.mkdir(parents=True, exist_ok=True)

LIVE_START = int(pd.Timestamp("2026-12-14 20:00:00", tz="UTC").value // 1_000_000)
GAP_MS = GAP * 1000
TFS = [
    ("5m", 300_000), ("15m", 900_000), ("30m", 1_800_000),
    ("1h", 3_600_000), ("2h", 7_200_000), ("4h", 14_400_000),
    ("8h", 28_800_000), ("1d", 86_400_000),
]
LOAD_COLS = ["ts", "high", "low", "close", "buy_vol", "sell_vol", "vwap"]


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def _merge_interval_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    a = pd.concat(parts, ignore_index=True).sort_values("bucket")
    g = a.groupby("bucket", sort=True)
    out = pd.DataFrame({
        "ts_interval": g.bucket.last().index.to_numpy(np.int64),
        "buy_vol_acc": g.buy.sum().to_numpy(float),
        "sell_vol_acc": g.sell.sum().to_numpy(float),
        "high_max": g.high.max().to_numpy(float),
        "low_min": g.low.min().to_numpy(float),
        "close_last": g.close.last().to_numpy(float),
        "vwap_last": g.vwap.last().to_numpy(float),
        "close_last_ts": g.ts.last().to_numpy(np.int64),
        "count_sec": g.size().to_numpy(np.int64),
    })
    total = out.buy_vol_acc + out.sell_vol_acc
    out["flow"] = 0.0
    out.loc[total > 1e-12, "flow"] = (
        (out.buy_vol_acc - out.sell_vol_acc) / total
    )[total > 1e-12]
    return out[[
        "ts_interval", "buy_vol_acc", "sell_vol_acc", "flow", "high_max",
        "low_min", "close_last", "vwap_last", "close_last_ts", "count_sec",
    ]]


def build_symbol_data(sym: str, intervals: list[int]):
    """Stream 1s CSV once; return interval dfs, 5m bars and memmapped 1s arrays."""
    src = DATA / sym / "aggregate_1s.csv"
    with src.open("r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    sep = "\t" if "\t" in first else (";" if ";" in first and "," not in first else ",")
    tmp = TMP_ROOT / sym
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    files = {c: (tmp / f"{c}.bin").open("wb") for c in ("ts", "high", "low", "close")}
    parts_by_iv = {iv: [] for iv in intervals}
    bar5_parts = []
    nrows = 0
    reader = pd.read_csv(
        src, sep=sep, usecols=LOAD_COLS, chunksize=2_000_000,
        dtype={"ts": "int64", "high": "float64", "low": "float64",
               "close": "float64", "buy_vol": "float64",
               "sell_vol": "float64", "vwap": "float64"},
        on_bad_lines="skip",
    )
    for ch in reader:
        if len(ch) == 0:
            continue
        ts = ch.ts.to_numpy(np.int64)
        files["ts"].write(ts.tobytes())
        for c in ("high", "low", "close"):
            files[c].write(ch[c].to_numpy(np.float64).tobytes())
        nrows += len(ch)
        for iv in intervals:
            iv_ms = iv * 1000
            tmp_df = pd.DataFrame({
                "bucket": (ts // iv_ms) * iv_ms,
                "ts": ts,
                "high": ch.high.to_numpy(float),
                "low": ch.low.to_numpy(float),
                "close": ch.close.to_numpy(float),
                "vwap": ch.vwap.to_numpy(float),
                "buy": ch.buy_vol.to_numpy(float),
                "sell": ch.sell_vol.to_numpy(float),
            })
            g = tmp_df.groupby("bucket", sort=True)
            parts_by_iv[iv].append(g.agg(
                buy=("buy", "sum"), sell=("sell", "sum"),
                high=("high", "max"), low=("low", "min"),
                close=("close", "last"), vwap=("vwap", "last"),
                ts=("ts", "last"),
            ).reset_index())
        b5 = (ts // 300_000) * 300_000
        bar5_parts.append(pd.DataFrame({
            "bucket": b5, "close": ch.close.to_numpy(float),
        }).groupby("bucket", sort=True).close.last().reset_index())
    for f in files.values():
        f.close()
    bars5 = pd.concat(bar5_parts, ignore_index=True).sort_values("bucket")
    bars5 = bars5.groupby("bucket", sort=True).close.last().reset_index()
    interval_dfs = {iv: _merge_interval_parts(parts_by_iv[iv]) for iv in intervals}
    arrays = {
        "ts": np.memmap(tmp / "ts.bin", dtype=np.int64, mode="r", shape=(nrows,)),
        "high": np.memmap(tmp / "high.bin", dtype=np.float64, mode="r", shape=(nrows,)),
        "low": np.memmap(tmp / "low.bin", dtype=np.float64, mode="r", shape=(nrows,)),
        "close": np.memmap(tmp / "close.bin", dtype=np.float64, mode="r", shape=(nrows,)),
    }
    return arrays, interval_dfs, bars5


def build_rsi_arrays(bars5: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for name, tf in TFS:
        if tf == 300_000:
            b = bars5.assign(k=bars5.bucket)
        else:
            tmp = bars5.assign(k=(bars5.bucket // tf) * tf)
            b = tmp.groupby("k", sort=True)["close"].last().reset_index()
        vals = rsi(b.close.astype(float), 14).to_numpy(float)
        out[name] = (b["k"].to_numpy(np.int64), vals)
    return out


def map_rsi(ts_arr: np.ndarray, arrays: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    out = pd.DataFrame({"ts": ts_arr})
    for tf, tf_ms in TFS:
        k, vals = arrays[tf]
        keys = ((ts_arr - 1) // tf_ms) * tf_ms
        idx = np.searchsorted(k, keys, side="left")
        ok = (idx < len(k)) & (k[np.clip(idx, 0, len(k) - 1)] == keys)
        col = np.full(len(ts_arr), np.nan)
        col[ok] = vals[idx[ok]]
        out[f"rsi_{tf}"] = col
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
        n=len(x),
        tp=int((x.exit_type == "tp").sum()),
        sl=int((x.exit_type == "sl").sum()),
        timeout=int((x.exit_type == "timeout").sum()),
        win=int((p > 0).sum()),
        net=round(float(p.sum()), 2),
        dd=round(dd, 2),
        max_losses=int(best),
    )


def process_symbol(sym: str) -> None:
    t_start = time.time()
    print(f"\n=== {sym}: streaming...", flush=True)
    intervals = sorted({int(c["interval"]) for c in CONFIGS[sym]})
    arrays_1s, interval_dfs, bars5 = build_symbol_data(sym, intervals)
    gap_pos = np.flatnonzero(np.diff(np.asarray(arrays_1s["ts"])) > GAP_MS)
    rsi_sig = build_rsi_arrays(bars5)
    # bars15 for existing 5m/15m RSI>50 config filters
    bars15_cache = {}
    for m in (5, 15):
        step = m * 60_000
        b = ((np.asarray(arrays_1s["ts"]) // step) * step)
        tmp = pd.DataFrame({"ts": b, "close": np.asarray(arrays_1s["close"])})
        g = tmp.groupby("ts", sort=True)
        bt = g.ts.first().index.to_numpy(np.int64)
        bc = g.close.last().to_numpy(float)
        bars15_cache[m] = (bt, rsi(pd.Series(bc), 14).to_numpy(float))

    events, backtests, base_trades_all = [], [], []
    comps, regs = {}, {}
    for c in CONFIGS[sym]:
        cfg = c["name"]
        direction = 1 if c["direction"] == "long" else -1
        interval = int(c["interval"])
        dint = interval_dfs[interval]
        ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(float)
        key = (interval, int(c["w"]))
        if key not in comps:
            comps[key] = compute_pfd_components(dint, int(c["w"]), "vwap", max_gap_sec=GAP)
            regs[key] = compute_regime_features(dint, comps[key], price_source="vwap",
                                                autocorr_window=0, vol_window=0,
                                                max_gap_sec=GAP)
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
            vol24=reg.get("vol24"), vol1h=reg.get("vol1h"), volspike=reg.get("volspike"),
        )
        rsi_filter = c.get("rsi")
        if isinstance(rsi_filter, str) and rsi_filter:
            minutes = 15 if c["rsi_tf"] == "15m" else 5
            bt, bv = bars15_cache[minutes]
            ct = bt + minutes * 60_000
            idx = np.searchsorted(ct, ts, side="right") - 1
            val = np.full(len(ts), np.nan)
            ok = idx >= 0
            val[ok] = bv[idx[ok]]
            m = np.isfinite(val) & ((val > 50) if rsi_filter == ">" else (val < 50))
            sig = np.where(m, sig, 0)
        sig = np.where(mask_ts(ts, regime_intervals(sym, c["regime"])), sig, 0)
        nz = sig != 0
        s_ts, s_dir, s_px = ts[nz], sig[nz].astype(np.int8), px[nz]
        print(f"  {cfg}: signals={len(s_ts)}", flush=True)

        sig_feat = map_rsi(s_ts, rsi_sig)
        base = simulate_market(s_ts, s_dir, s_px, arrays_1s, gap_pos, tp=float(c["tp"]), sl=float(c["sl"]))
        base_hist = base[base.entry_ts < LIVE_START].copy()
        base_hist["year"] = pd.to_datetime(base_hist.entry_ts, unit="ms", utc=True).dt.year
        base_feat = map_rsi(base_hist.entry_ts.to_numpy(np.int64), rsi_sig)
        base_hist = pd.concat([base_hist.reset_index(drop=True),
                               base_feat.drop(columns="ts")], axis=1)
        if len(base_hist):
            base_hist.insert(0, "symbol", sym)
            base_hist.insert(1, "config", cfg)
            base_trades_all.append(base_hist)
        else:
            base_hist = pd.DataFrame(columns=list(base.columns) +
                                     [f"rsi_{x}" for x, _ in TFS] + ["symbol", "config", "year"])

        for scope, part in [("hist", base_hist), ("hist_2024", base_hist[base_hist.year == 2024]),
                            ("hist_2025", base_hist[base_hist.year == 2025]),
                            ("hist_2026", base_hist[base_hist.year == 2026])]:
            backtests.append(dict(symbol=sym, config=cfg, regime=c["regime"],
                                  direction=direction, filter="baseline", tf="",
                                  threshold="", scope=scope, **metrics(part)))

        thresholds = [25, 30, 35, 40] if direction > 0 else [60, 65, 70, 75]
        op = "lt" if direction > 0 else "gt"
        candidate_conds = []
        for tf, _ in TFS:
            col = f"rsi_{tf}"
            for th in thresholds:
                mask = (base_hist[col] < th) if direction > 0 else (base_hist[col] > th)
                ex = base_hist[mask]
                keep = base_hist[~mask]
                n = len(base_hist)
                row = dict(symbol=sym, config=cfg, regime=c["regime"], direction=direction,
                           n_total=n, tf=tf, threshold=th, op=op,
                           cut_n=len(ex),
                           cut_pct=round(len(ex) / n * 100, 1) if n else 0.0)
                if len(ex):
                    cut_pnl = ex.pnl_pct.to_numpy(float)
                    keep_pnl = keep.pnl_pct.to_numpy(float)
                    row.update(
                        cut_tp=int((ex.exit_type == "tp").sum()),
                        cut_sl=int((ex.exit_type == "sl").sum()),
                        cut_timeout=int((ex.exit_type == "timeout").sum()),
                        cut_win=int((cut_pnl > 0).sum()),
                        cut_net=round(float(cut_pnl.sum()), 2),
                        cut_mean=round(float(cut_pnl.mean()), 3),
                    )
                    if len(cut_pnl) >= 2 and len(keep_pnl) >= 2:
                        row["p_ttest"] = float(stats.ttest_ind(
                            cut_pnl, keep_pnl, equal_var=False, alternative="less").pvalue)
                        row["p_mwu"] = float(stats.mannwhitneyu(
                            cut_pnl, keep_pnl, alternative="less").pvalue)
                    else:
                        row["p_ttest"] = np.nan
                        row["p_mwu"] = np.nan
                else:
                    row.update(cut_tp=0, cut_sl=0, cut_timeout=0, cut_win=0,
                               cut_net=0.0, cut_mean=np.nan, p_ttest=np.nan, p_mwu=np.nan)
                row["keep_n"] = len(keep)
                row["keep_tp"] = int((keep.exit_type == "tp").sum())
                row["keep_net"] = round(float(keep.pnl_pct.sum()), 2) if len(keep) else 0.0
                for y in (2024, 2025, 2026):
                    ey = ex[ex.year == y]
                    row[f"cut_{y}_n"] = len(ey)
                    row[f"cut_{y}_net"] = round(float(ey.pnl_pct.sum()), 2) if len(ey) else 0.0
                    row[f"cut_{y}_tp"] = int((ey.exit_type == "tp").sum()) if len(ey) else 0
                events.append(row)
                if len(ex) >= 8 and row["cut_net"] < 0:
                    candidate_conds.append((tf, th, direction, row["cut_net"]))
        canonical_tf, canonical_th = ("4h", 35) if direction > 0 else ("4h", 65)
        if (canonical_tf, canonical_th, direction) not in [(x[0], x[1], x[2]) for x in candidate_conds]:
            candidate_conds.append((canonical_tf, canonical_th, direction, None))

        for tf, th, d, _ in candidate_conds:
            col_sig = f"rsi_{tf}"
            mask_sig = (sig_feat[col_sig] < th) if d > 0 else (sig_feat[col_sig] > th)
            keep_mask = ~mask_sig.to_numpy()
            t = simulate_market(s_ts[keep_mask], s_dir[keep_mask], s_px[keep_mask],
                                arrays_1s, gap_pos, tp=float(c["tp"]), sl=float(c["sl"]))
            thist = t[t.entry_ts < LIVE_START].copy()
            thist["year"] = pd.to_datetime(thist.entry_ts, unit="ms", utc=True).dt.year
            fname = f"{tf}_rsi_{op}_{th}"
            for scope, part in [("hist", thist), ("hist_2024", thist[thist.year == 2024]),
                                ("hist_2025", thist[thist.year == 2025]),
                                ("hist_2026", thist[thist.year == 2026])]:
                backtests.append(dict(symbol=sym, config=cfg, regime=c["regime"],
                                      direction=direction, filter=fname, tf=tf,
                                      threshold=th, scope=scope, **metrics(part)))
        del base, base_hist, base_feat, sig_feat

    pd.DataFrame(events).to_csv(PER_SYM / f"{sym}_events.csv", index=False)
    pd.DataFrame(backtests).to_csv(PER_SYM / f"{sym}_backtests.csv", index=False)
    if base_trades_all:
        pd.concat(base_trades_all, ignore_index=True).to_csv(PER_SYM / f"{sym}_trades.csv", index=False)
    print(f"  done {sym} in {time.time() - t_start:.1f}s", flush=True)
    del arrays_1s, interval_dfs, bars5, bars15_cache, rsi_sig, comps, regs
    gc.collect()
    shutil.rmtree(TMP_ROOT / sym, ignore_errors=True)


def main() -> None:
    syms = sys.argv[1:] or list(CONFIGS)
    for sym in syms:
        process_symbol(sym)
    ev_files = sorted(PER_SYM.glob("*_events.csv"))
    bt_files = sorted(PER_SYM.glob("*_backtests.csv"))
    tr_files = sorted(PER_SYM.glob("*_trades.csv"))
    if ev_files:
        pd.concat([pd.read_csv(f) for f in ev_files], ignore_index=True).to_csv(
            OUT / "events_all.csv", index=False)
    if bt_files:
        pd.concat([pd.read_csv(f) for f in bt_files], ignore_index=True).to_csv(
            OUT / "backtests_all.csv", index=False)
    if tr_files:
        pd.concat([pd.read_csv(f) for f in tr_files], ignore_index=True).to_csv(
            OUT / "baseline_trades.csv", index=False)
    print("\ncombined outputs written to", OUT, flush=True)


if __name__ == "__main__":
    main()
