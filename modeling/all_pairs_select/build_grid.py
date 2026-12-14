#!/usr/bin/env python3
"""Per-pair grid: market-only vs limit+market over N=1..15, T=2..10.

For every pair we evaluate all 135 (N,T) combinations, combine its configs,
and select a robust winner:
  * center net >= market_net + MIN_GAIN;
  * 3x3 neighbourhood median >= market_net + MIN_GAIN/2;
  * maximise the neighbourhood median (stability), tie-break by net, DD, streak.
If no combo qualifies -> market-only.

Outputs in modeling/all_pairs_select:
  grid_metrics.csv, selected.csv, trades_market/<SYM>.csv, trades_selected/<SYM>.csv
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
TICKS = json.loads((HERE.parent / "all_pairs" / "ticks.json").read_text())
GRID_N = list(range(1, 16))
GRID_T = list(range(2, 11))
T_WAIT_DEFAULT = 5
N_DEFAULT = 10


def tick_size(sym: str) -> float:
    rec = TICKS[sym]
    for cat in ("linear", "spot"):
        if cat in rec and rec[cat].get("tickSize"):
            return float(rec[cat]["tickSize"])
    raise KeyError(sym)


def pair_metrics(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(trades=0, net=0.0, pf=0.0, dd=0.0, maxL=0, avgL=0.0,
                    win=0.0, entry_limit=0.0, tp_limit=0.0)
    t = t.sort_values(["exit_ts", "entry_ts"])
    p = t.pnl_pct.to_numpy(float)
    wp = t.wpnl.to_numpy(float)
    wins, losses = p[p > 0], p[p < 0]
    gp, gl = wins.sum(), -losses.sum()
    eq = np.r_[0.0, np.cumsum(wp)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    lengths, cur = [], 0
    for v in p:
        if v < 0:
            cur += 1
        else:
            if cur:
                lengths.append(cur)
            cur = 0
    if cur:
        lengths.append(cur)
    tp = t[t.exit_type.isin(["tp", "tp_limit", "tp_market"])]
    return dict(
        trades=int(len(t)), net=round(float(wp.sum()), 2),
        pf=round(float(gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)), 3),
        dd=round(dd, 2), maxL=int(max(lengths) if lengths else 0),
        avgL=round(float(np.mean(lengths)) if lengths else 0.0, 2),
        win=round(float((p > 0).mean() * 100), 2),
        entry_limit=round(float((t.entry_type == "limit").mean() * 100), 2),
        tp_limit=round(float((tp.exit_type == "tp_limit").mean() * 100) if len(tp) else 0.0, 2),
    )


def prepare_pair(sym: str):
    cfgs = CONFIGS[sym]
    tick = tick_size(sym)
    print(f"\n=== {sym}: tick={tick}", flush=True)
    df = load_aggregated_1s(DATA / sym / "aggregate_1s.csv")
    arrays = df_to_arrays(df)
    gap_pos = np.flatnonzero(np.diff(arrays["ts"]) > GAP * 1000)
    bars = {m: bars15(df, m) for m in (5, 15)}
    dints, comps, regs = {}, {}, {}
    sigs, market = {}, {}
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
        sigs[c["name"]] = (s_ts, s_dir, s_px)
        mkt = simulate_market(s_ts, s_dir, s_px, arrays, gap_pos,
                              tp=float(c["tp"]), sl=float(c["sl"]))
        mkt.insert(0, "config", c["name"])
        mkt.insert(1, "symbol", sym)
        mkt.insert(2, "regime", c["regime"])
        mkt.insert(3, "weight", float(c["weight"]))
        mkt["wpnl"] = mkt["weight"] * mkt["pnl_pct"]
        market[c["name"]] = mkt
        print(f"  {c['name']}: signals={len(s_ts):,} market={len(mkt)} "
              f"net={mkt.wpnl.sum():+.2f}", flush=True)
    return cfgs, tick, arrays, gap_pos, sigs, market


def simulate_pair(sym, cfgs, tick, arrays, gap_pos, sigs, N, T):
    frames = []
    for c in cfgs:
        ts, dr, px = sigs[c["name"]]
        t = simulate_limit(ts, dr, px, arrays, gap_pos, T=T, N=N, tick=tick,
                           tp=float(c["tp"]), sl=float(c["sl"]))
        t.insert(0, "config", c["name"])
        t.insert(1, "symbol", sym)
        t.insert(2, "regime", c["regime"])
        t.insert(3, "weight", float(c["weight"]))
        frames.append(t)
    pair = pd.concat(frames, ignore_index=True)
    pair["wpnl"] = pair["weight"] * pair["pnl_pct"]
    return pair


def select_combo(grid: pd.DataFrame, market_net: float, min_gain: float) -> dict:
    idx = grid.set_index(["N", "T"])
    pivot = idx["net"].unstack("T")
    best, raw = None, None
    for N in GRID_N:
        for T in GRID_T:
            center = float(pivot.loc[N, T])
            n0, n1 = max(GRID_N[0], N - 1), min(GRID_N[-1], N + 1)
            t0, t1 = max(GRID_T[0], T - 1), min(GRID_T[-1], T + 1)
            smoothed = float(np.nanmedian(pivot.loc[n0:n1, t0:t1].to_numpy()))
            row = idx.loc[(N, T)]
            cand = dict(N=N, T=T, net=center, smoothed=smoothed,
                        dd=float(row["dd"]), maxL=int(row["maxL"]))
            if raw is None or (cand["net"], -cand["dd"], -cand["maxL"]) > (
                    raw["net"], -raw["dd"], -raw["maxL"]):
                raw = cand
            if center >= market_net + min_gain and smoothed >= market_net + min_gain * 0.5:
                score = (smoothed, center, -cand["dd"], -cand["maxL"], -N, -T)
                if best is None or score > best["score"]:
                    best = dict(cand, score=score)
    if best is None:
        return dict(mode="market", N=None, T=None, net=market_net, smoothed=market_net,
                    dd=None, maxL=None, raw=raw)
    return dict(mode="limit", **best, raw=raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*", default=None)
    ap.add_argument("--min-gain", type=float, default=1.0)
    args = ap.parse_args()
    syms = args.symbols or list(CONFIGS)
    (HERE / "trades_market").mkdir(parents=True, exist_ok=True)
    (HERE / "trades_selected").mkdir(parents=True, exist_ok=True)

    all_grid, all_sel = [], []
    for sym in syms:
        cfgs, tick, arrays, gap_pos, sigs, market = prepare_pair(sym)
        market_pair = pd.concat(market.values(), ignore_index=True)
        market_net = float(market_pair.wpnl.sum())
        market_pair.to_csv(HERE / "trades_market" / f"{sym}.csv", index=False)

        rows, trades_by_nt = [], {}
        for N in GRID_N:
            for T in GRID_T:
                pair = simulate_pair(sym, cfgs, tick, arrays, gap_pos, sigs, N, T)
                m = pair_metrics(pair)
                cn = pair.groupby("config").wpnl.sum()
                row = dict(symbol=sym, N=N, T=T, **m,
                           market_net=round(market_net, 2),
                           delta_net=round(m["net"] - market_net, 2),
                           config_nets=";".join(f"{k}:{v:+.2f}" for k, v in cn.items()))
                pair["year"] = pd.to_datetime(pair.exit_ts, unit="ms", utc=True).dt.year
                for y in (2024, 2025, 2026):
                    my = pair_metrics(pair[pair.year == y])
                    row[f"net_{y}"] = my["net"]
                    row[f"dd_{y}"] = my["dd"]
                    row[f"maxL_{y}"] = my["maxL"]
                    row[f"trades_{y}"] = my["trades"]
                rows.append(row)
                trades_by_nt[(N, T)] = pair
            print(f"  {sym} N={N:2d}: done", flush=True)
        grid = pd.DataFrame(rows)
        sel = select_combo(grid, market_net, args.min_gain)
        all_grid.append(grid)
        if sel["mode"] == "market":
            selected = market_pair.copy()
        else:
            selected = trades_by_nt[(sel["N"], sel["T"])].copy()
        selected["selected_mode"] = sel["mode"]
        selected["selected_N"] = sel["N"] if sel["N"] is not None else 0
        selected["selected_T"] = sel["T"] if sel["T"] is not None else 0
        selected.to_csv(HERE / "trades_selected" / f"{sym}.csv", index=False)

        row = dict(symbol=sym, mode=sel["mode"], N=sel["N"], T=sel["T"],
                   selected_net=round(sel["net"], 2), smoothed_net=round(sel["smoothed"], 2),
                   selected_dd=sel["dd"], selected_maxL=sel["maxL"],
                   market_net=round(market_net, 2),
                   gain_vs_market=round(sel["net"] - market_net, 2))
        if sel["raw"]:
            row.update(raw_N=sel["raw"]["N"], raw_T=sel["raw"]["T"],
                       raw_net=sel["raw"]["net"],
                       raw_gain=round(sel["raw"]["net"] - market_net, 2))
        all_sel.append(row)
        print(f"{sym}: selected {sel['mode']} N={sel['N']} T={sel['T']} "
              f"net={sel['net']:+.2f} (market {market_net:+.2f}, raw best "
              f"N={sel['raw']['N']} T={sel['raw']['T']} net={sel['raw']['net']:+.2f})", flush=True)
        del cfgs, arrays, gap_pos, sigs, market, market_pair, trades_by_nt
        gc.collect()

    pd.concat(all_grid, ignore_index=True).to_csv(HERE / "grid_metrics.csv", index=False)
    pd.DataFrame(all_sel).to_csv(HERE / "selected.csv", index=False)
    print("\nwrote", HERE / "grid_metrics.csv", HERE / "selected.csv")


if __name__ == "__main__":
    main()
