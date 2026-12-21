#!/usr/bin/env python3
"""Build fresh-data trades for the current live policy (adopted hybrid + filters).

Period: fresh data through 2026-12-19 23:59 UTC (END_EXCL = 2026-12-20 UTC).
Fees unchanged: market 16 bps/side, limit 6.4 bps/side.
Adopted execution policy:
  * limit N=5 ticks / T=5 s for BTC, BCH, ETH, NEAR, DOT;
  * market-only for the other 8 pairs.

Reads active extra-RSI filters from symbols/<SYM>.ini for the 5 filtered configs:
  DOGE_S1, JUP_SC2, MNT_FL1, XRP_XC4, BTC_F1t3.

Produces (modeling/all_pairs_select/current_fresh/):
  current_live_trades.csv      filtered + adopted execution (current live)
  baseline_policy_trades.csv   unfiltered + adopted execution (old policy, fresh data)
  market_filtered_trades.csv   filtered, market-only (coverage reference)
  market_baseline_trades.csv   unfiltered, market-only (coverage reference)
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
from limit_model import simulate_limit, simulate_market  # noqa: E402
import analyze_all as tfa  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "current_fresh"
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data")
SYMS = sorted(CONFIGS)
LIMIT_PAIRS = {"BTCUSDT", "BCHUSDT", "ETHUSDT", "NEARUSDT", "DOTUSDT"}
T_WAIT = 5
N_TICKS = 5
FEE_MARKET = 16.0
FEE_LIMIT = 6.4
MAX_HOLD = 172_800
TICKS = __import__("json").loads(
    (ROOT / "modeling/all_pairs/ticks.json").read_text())

FILTER_SECTIONS = {
    ("DOGEUSDT", "DOGE_S1"): "PFD_S1_TP8",
    ("JUPUSDT", "JUP_SC2"): "PFD_SC2_SHORT",
    ("MNTUSDT", "MNT_FL1"): "PFD_FL1_FLAT",
    ("XRPUSDT", "XRP_XC4"): "PFD_XC4_LONG",
    ("BTCUSDT", "BTC_F1t3"): "PFD_F1T3_FLAT",
}
TF_LABEL = {tf_ms: label for label, tf_ms in tfa.TFS}


def tick_size(sym: str) -> float:
    rec = TICKS[sym]
    for cat in ("linear", "spot"):
        if cat in rec and rec[cat].get("tickSize"):
            return float(rec[cat]["tickSize"])
    raise KeyError(sym)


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


def main() -> None:
    filters = read_extra_filters()
    print("active extra filters:", filters, flush=True)
    t0 = time.time()
    buckets = {k: [] for k in (
        "current_live", "baseline_policy", "market_filtered", "market_baseline")}

    for sym in SYMS:
        intervals = sorted({int(c["interval"]) for c in CONFIGS[sym]})
        arrays, intdfs, bars5 = tfa.build_symbol_data(sym, intervals)
        gap = np.flatnonzero(np.diff(np.asarray(arrays["ts"])) > tfa.GAP_MS)
        rsi_arr = tfa.build_rsi_arrays(bars5)
        bars15_cache = {}
        for m in (5, 15):
            step = m * 60_000
            b = ((np.asarray(arrays["ts"]) // step) * step)
            tmp = pd.DataFrame({"ts": b, "close": np.asarray(arrays["close"])})
            g = tmp.groupby("ts", sort=True)
            bt = g.ts.first().index.to_numpy(np.int64)
            bc = g.close.last().to_numpy(float)
            bars15_cache[m] = (bt, tfa.rsi(pd.Series(bc), 14).to_numpy(float))

        comps, regs = {}, {}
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
                    dint, comps[key], price_source="vwap",
                    autocorr_window=0, vol_window=0, max_gap_sec=GAP)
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

            # filtered signals: apply extra-RSI from symbols/<SYM>.ini
            sig_f = sig.copy()
            if (sym, cfg) in filters:
                f = filters[(sym, cfg)]
                direction = c["direction"]
                if f["block_direction"] == direction:
                    label = TF_LABEL.get(f["timeframe_ms"])
                    if label is None:
                        raise KeyError(f"unsupported timeframe {f['timeframe_ms']}")
                    if f["period"] != 14:
                        # build RSI for requested period from cached bars5
                        tfms = f["timeframe_ms"]
                        if tfms == 300_000:
                            b = bars5.assign(k=bars5.bucket)
                        else:
                            b = bars5.assign(k=(bars5.bucket // tfms) * tfms)
                            b = b.groupby("k", sort=True)["close"].last().reset_index()
                        valarr = tfa.rsi(b.close.astype(float), f["period"]).to_numpy(float)
                        arr = (b["k"].to_numpy(np.int64), valarr)
                    else:
                        arr = rsi_arr[label]
                    k, vals = arr
                    keys = ((ts - 1) // f["timeframe_ms"]) * f["timeframe_ms"]
                    idx = np.searchsorted(k, keys, side="left")
                    ok = (idx < len(k)) & (k[np.clip(idx, 0, len(k) - 1)] == keys)
                    rv = np.full(len(ts), np.nan)
                    rv[ok] = vals[idx[ok]]
                    if f["comparison"] == "<":
                        block = np.isfinite(rv) & (rv < f["threshold"])
                    elif f["comparison"] == ">":
                        block = np.isfinite(rv) & (rv > f["threshold"])
                    else:
                        raise ValueError(f"bad comparison {f['comparison']}")
                    sig_f = np.where(block, 0, sig_f)
            nzf = sig_f != 0
            f_ts, f_dir, f_px = ts[nzf], sig_f[nzf].astype(np.int8), px[nzf]

            tick = tick_size(sym)
            def run_market(t_ts, d, p):
                return simulate_market(t_ts, d, p, arrays, gap, fee=FEE_MARKET,
                                       tp=float(c["tp"]), sl=float(c["sl"]),
                                       max_hold=MAX_HOLD)
            def run_policy(t_ts, d, p):
                if sym in LIMIT_PAIRS:
                    return simulate_limit(t_ts, d, p, arrays, gap, T=T_WAIT, N=N_TICKS,
                                          tick=tick, fee_market=FEE_MARKET,
                                          fee_limit=FEE_LIMIT, tp=float(c["tp"]),
                                          sl=float(c["sl"]), max_hold=MAX_HOLD)
                return run_market(t_ts, d, p)
            def decorate(t):
                if t.empty:
                    return t
                t.insert(0, "config", cfg)
                t.insert(1, "symbol", sym)
                t.insert(2, "regime", c["regime"])
                t.insert(3, "weight", float(c["weight"]))
                t["wpnl"] = float(c["weight"]) * t["pnl_pct"].astype(float)
                return t

            mb = run_market(s_ts, s_dir, s_px)
            mf = run_market(f_ts, f_dir, f_px) if (sym, cfg) in filters else mb.copy()
            pb = run_policy(s_ts, s_dir, s_px)
            pf = run_policy(f_ts, f_dir, f_px) if (sym, cfg) in filters else pb.copy()
            buckets["market_baseline"].append(decorate(mb))
            buckets["market_filtered"].append(decorate(mf))
            buckets["baseline_policy"].append(decorate(pb))
            buckets["current_live"].append(decorate(pf))
            print(f"  {sym} {cfg}: sig={len(s_ts)} filtered_sig={len(f_ts)} "
                  f"market={len(mb)}/{mf.pnl_pct.sum():+.2f} "
                  f"policy={len(pb)}/{pf.pnl_pct.sum():+.2f}", flush=True)
        del arrays, intdfs, bars5, rsi_arr, bars15_cache, comps, regs
        gc.collect()
        shutil.rmtree(tfa.TMP_ROOT / sym, ignore_errors=True)
        print(f"  done {sym} {time.time()-t0:.1f}s", flush=True)

    for key, frames in buckets.items():
        all_t = pd.concat(frames, ignore_index=True)
        all_t.to_csv(OUT / f"{key}_trades.csv", index=False)
        print(key, len(all_t), round(all_t.pnl_pct.sum(), 2), flush=True)


if __name__ == "__main__":
    main()
