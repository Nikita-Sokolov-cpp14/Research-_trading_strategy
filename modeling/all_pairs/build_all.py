#!/usr/bin/env python3
"""Build market and limit-order trades for all 13 working pairs.

Signals are exactly the coverage configs (`research/coverage/generate_portfolio.py`),
each applied only inside its own regime.  For every pair we simulate:
  * market baseline: fee 16 bps per side;
  * limit model: T=5 s, offset N=10 * Bybit tick, limit fee 6.4 bps.

Outputs (modeling/all_pairs):
  trades_market/<SYM>.csv
  trades_limit/<SYM>.csv
  all_market.csv / all_limit.csv
  meta.json

Usage:
  PYTHONPATH=. python3 modeling/all_pairs/build_all.py
  PYTHONPATH=. python3 modeling/all_pairs/build_all.py BTCUSDT ETHUSDT
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))

from generate_portfolio import (  # noqa: E402
    CONFIGS, GAP, bars15, compute_pfd_components, compute_regime_features,
    compute_signals_from_components, mask_ts, regime_intervals,
)
from limit_model import simulate_limit, simulate_market  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import aggregate_intervals  # noqa: E402

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data")
HERE = Path(__file__).resolve().parent
OUT_M = HERE / "trades_market"
OUT_L = HERE / "trades_limit"
TICKS = json.loads((HERE / "ticks.json").read_text())
T_WAIT = 5
N_TICKS = 10


def tick_size(sym: str) -> float:
    rec = TICKS[sym]
    for cat in ("linear", "spot"):
        if cat in rec and rec[cat].get("tickSize"):
            return float(rec[cat]["tickSize"])
    raise KeyError(f"no tick for {sym}")


def build_pair(sym: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfgs = CONFIGS[sym]
    tick = tick_size(sym)
    print(f"\n=== {sym}: tick={tick}, configs={[c['name'] for c in cfgs]}", flush=True)
    df = load_aggregated_1s(DATA / sym / "aggregate_1s.csv")
    arrays = df_to_arrays(df)
    ts1 = arrays["ts"]
    gap_pos = np.flatnonzero(np.diff(ts1) > GAP * 1000)
    print(f"{sym}: rows={len(df):,} gaps={len(gap_pos):,}", flush=True)

    bars = {m: bars15(df, m) for m in (5, 15)}
    dints, comps, regs = {}, {}, {}
    market_rows, limit_rows = [], []
    for c in cfgs:
        interval = int(c["interval"])
        if interval not in dints:
            dints[interval] = aggregate_intervals(df, interval)
        dint = dints[interval]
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
            vol24=reg.get("vol24"), vol1h=reg.get("vol1h"), volspike=reg.get("volspike"))
        rsi = c.get("rsi")
        if isinstance(rsi, str) and rsi:
            minutes = 15 if c["rsi_tf"] == "15m" else 5
            bt, bv = bars[minutes]
            ct = bt + minutes * 60_000
            idx = np.searchsorted(ct, ts, side="right") - 1
            val = np.full(len(ts), np.nan)
            ok = idx >= 0
            val[ok] = bv[idx[ok]]
            m = np.isfinite(val) & ((val > 50) if rsi == ">" else (val < 50))
            sig = np.where(m, sig, 0)
        sig = np.where(mask_ts(ts, regime_intervals(sym, c["regime"])), sig, 0)
        nz = sig != 0
        s_ts, s_dir, s_px = ts[nz], sig[nz].astype(np.int8), px[nz]
        print(f"  {c['name']}: signals={int(nz.sum()):,}", flush=True)
        if len(s_ts) == 0:
            continue

        mkt = simulate_market(s_ts, s_dir, s_px, arrays, gap_pos,
                              tp=float(c["tp"]), sl=float(c["sl"]))
        lim = simulate_limit(s_ts, s_dir, s_px, arrays, gap_pos,
                             T=T_WAIT, N=N_TICKS, tick=tick,
                             tp=float(c["tp"]), sl=float(c["sl"]))
        for frame in (mkt, lim):
            frame.insert(0, "config", c["name"])
            frame.insert(1, "symbol", sym)
            frame.insert(2, "regime", c["regime"])
            frame.insert(3, "weight", float(c["weight"]))
        market_rows.append(mkt)
        limit_rows.append(lim)
        print(f"  {c['name']}: market={len(mkt)} net={mkt.pnl_pct.sum():+.2f} | "
              f"limit={len(lim)} net={lim.pnl_pct.sum():+.2f}", flush=True)

    del df, arrays, dints, comps, regs, bars
    gc.collect()
    return (pd.concat(market_rows, ignore_index=True) if market_rows else pd.DataFrame(),
            pd.concat(limit_rows, ignore_index=True) if limit_rows else pd.DataFrame())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", default=None)
    args = ap.parse_args()
    syms = args.symbols or list(CONFIGS)
    OUT_M.mkdir(parents=True, exist_ok=True)
    OUT_L.mkdir(parents=True, exist_ok=True)
    all_m, all_l = [], []
    for sym in syms:
        m, l = build_pair(sym)
        if not m.empty:
            m.to_csv(OUT_M / f"{sym}.csv", index=False)
            l.to_csv(OUT_L / f"{sym}.csv", index=False)
            all_m.append(m)
            all_l.append(l)
    if all_m:
        pd.concat(all_m, ignore_index=True).to_csv(HERE / "all_market.csv", index=False)
        pd.concat(all_l, ignore_index=True).to_csv(HERE / "all_limit.csv", index=False)
    meta = {
        "T_wait_sec": T_WAIT,
        "N_ticks": N_TICKS,
        "tick_sizes": {s: tick_size(s) for s in syms},
        "symbols": syms,
        "configs": {s: [c["name"] for c in CONFIGS[s]] for s in syms},
    }
    (HERE / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print("\nwrote", HERE / "all_market.csv", HERE / "all_limit.csv")


if __name__ == "__main__":
    main()
