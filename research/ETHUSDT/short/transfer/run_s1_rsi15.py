#!/usr/bin/env python3
"""Transfer test: BTCUSDT S1 / S1_rsi15 -> ETHUSDT short regime windows.

The strategy parameters are read from research/BTCUSDT/S1_rsi15_params.yaml and are
not modified. Only the entry filter is varied:
    none        - S1 without the RSI filter
    rsi<50 15m  - the fixed S1_rsi15 variant
    rsi<50 5m   - side check

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/regime_checks/check_s1_rsi15.py rebound

Outputs (research/ETHUSDT/short/transfer/results/):
    s1_rsi15_<regime>_per_window.csv
    s1_rsi15_<regime>_aggregate.csv
    s1_rsi15_<regime>_fee.csv
    s1_rsi15_<regime>_trades.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/ETHUSDT"))

from market_data import load_5m, resample_bars  # noqa: E402
from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.metrics import time_in_position_sec  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals,
    compute_pfd_components,
    compute_regime_features,
    compute_signals_from_components,
)

HERE = Path(__file__).resolve().parent
CONFIG = ROOT / "research/BTCUSDT/S1_rsi15_params.yaml"  # BTC config, unchanged
PERIODS = ROOT / "research/ETHUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"
WINDOW_DIR = Path("/tmp/opencode/eth_windows")
OUT = HERE / "results"
FEE_BPS = 16.0
DAY_MS = 86_400_000


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Same implementation as research/BTCUSDT/out/wf_short_regime/validate_s1_rsi.py."""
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


def rsi_at_entries(bars: pd.DataFrame, entry_ts: np.ndarray, minutes: int) -> np.ndarray:
    close_time = bars["ts"].to_numpy(np.int64) + int(minutes) * 60_000
    values = rsi(bars["close"]).to_numpy(float)
    idx = np.searchsorted(close_time, entry_ts, side="right") - 1
    out = np.full(len(entry_ts), np.nan)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def max_consecutive_losses(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def metrics(trades: pd.DataFrame, in_pos_sec: float, total_sec: float) -> dict:
    if trades.empty:
        return dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                    dd=0.0, max_losses=0, tp=0, sl=0, timeout=0, gap=0,
                    avg_hold_h=0.0, time_in_pos_pct=0.0)
    pnl = trades.sort_values("entry_ts")["pnl_pct"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    reasons = trades["exit_reason"].value_counts().to_dict()
    return dict(
        trades=int(len(pnl)),
        net=round(float(pnl.sum()), 2),
        expectancy=round(float(pnl.mean()), 3),
        win_rate=round(float((pnl > 0).mean() * 100), 1),
        pf=round(float(min(pf, 999.0)), 2),
        dd=round(dd, 2),
        max_losses=max_consecutive_losses(pnl),
        tp=int(reasons.get("tp", 0)),
        sl=int(reasons.get("sl", 0)),
        timeout=int(reasons.get("timeout", 0)),
        gap=int(reasons.get("gap", 0)),
        avg_hold_h=round(float(trades["hold_sec"].mean()) / 3600, 1),
        time_in_pos_pct=round(in_pos_sec / total_sec * 100, 1) if total_sec else 0.0,
    )


def window_specs(regime: str) -> list[dict]:
    periods = pd.read_csv(PERIODS, parse_dates=["start", "end"])
    periods = periods[periods.regime == regime].sort_values("start").reset_index(drop=True)
    specs = []
    for row in periods.itertuples():
        start_day = pd.Timestamp(row.start).normalize()
        end_day = pd.Timestamp(row.end).normalize()
        label = f"{regime}_{start_day:%Y%m%d}_{end_day:%Y%m%d}"
        start_ts = int(start_day.value // 1_000_000)
        end_ts = int((end_day + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=label, file=WINDOW_DIR / f"{label}.csv",
                          start=start_ts, end=end_ts,
                          days=(end_ts - start_ts + 1) / DAY_MS,
                          regime_return=float(row.return_pct),
                          duration_days=int(row.duration_days)))
    return specs


def main() -> None:
    regime = sys.argv[1] if len(sys.argv) > 1 else "short"
    cfg = yaml.safe_load(CONFIG.read_text())
    p = {k: v[0] for k, v in cfg["params"].items()}
    flt = cfg["entry_filter"]
    minutes = 15 if flt["timeframe"] == "15m" else 5
    cmp_op = flt["comparison"]
    thr = float(flt["threshold"])

    OUT.mkdir(parents=True, exist_ok=True)
    base5 = load_5m()
    bars15 = resample_bars(base5, "15min")
    specs = window_specs(regime)
    print(f"regime={regime} windows={len(specs)} config=S1_rsi15 "
          f"(filter {flt['timeframe']} {cmp_op} {thr:g})")

    rows, all_trades = [], []
    for spec in specs:
        if not spec["file"].exists():
            raise FileNotFoundError(f"missing {spec['file']}; run extract_regime_windows.py {regime}")
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        dint = aggregate_intervals(df1, int(p["interval_sec"]))
        ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(np.float64)
        comp = compute_pfd_components(dint, int(p["window_size"]),
                                      str(p["price_source"]), max_gap_sec=3600)
        reg = compute_regime_features(
            dint, comp, price_source=str(p["price_source"]),
            autocorr_window=int(p["autocorr_window"]), vol_window=int(p["vol_window"]),
            max_gap_sec=3600)
        signal = compute_signals_from_components(
            dint, comp, float(p["sigma"]),
            signal_mode=str(p["signal_mode"]),
            confirm_intervals=int(p["confirm_intervals"]),
            trend_ema_span=int(p["trend_ema_span"]),
            trend_filter_mode=str(p["trend_filter_mode"]),
            direction=str(p["direction"]),
            pz_weight=float(p["pz_weight"]), intz_weight=float(p["intz_weight"]),
            trend_prices=dint["vwap_last" if p["price_source"] == "vwap" else "close_last"].to_numpy(np.float64),
            trend_strength_min=float(p["trend_strength_min"]),
            autocorr_window=int(p["autocorr_window"]), autocorr_mode=str(p["autocorr_mode"]),
            autocorr_threshold=float(p["autocorr_threshold"]),
            autocorr=reg.get("autocorr"),
            vol_window=int(p["vol_window"]), vol_ratio_min=float(p["vol_ratio_min"]),
            vol_ratio_max=float(p["vol_ratio_max"]), vol_ratio=reg.get("vol_ratio"),
            vol24_max=float(p["vol24_max"]), vol1h_max=float(p["vol1h_max"]),
            volspike_max=float(p["volspike_max"]),
            vol24=reg.get("vol24"), vol1h=reg.get("vol1h"), volspike=reg.get("volspike"),
        )
        rsi15 = rsi_at_entries(bars15, ts, 15)
        rsi5 = rsi_at_entries(base5, ts, 5)
        masks = {
            "none": np.ones(len(ts), dtype=bool),
            f"rsi{cmp_op}50 15m": np.isfinite(rsi15) & ((rsi15 < thr) if cmp_op == "<" else (rsi15 > thr)),
            f"rsi{cmp_op}50 5m": np.isfinite(rsi5) & ((rsi5 < thr) if cmp_op == "<" else (rsi5 > thr)),
        }
        total_sec = (spec["end"] - spec["start"]) / 1000.0
        for name, mask in masks.items():
            sg = np.where(mask, signal, 0).astype(np.int8)
            res = run_backtest(
                ts, sg, px, arrays,
                float(p["take_profit"]), float(p["stop_loss"]), int(p["max_hold_sec"]),
                FEE_BPS, True, start_ts=spec["start"], end_ts=spec["end"], max_gap_sec=3600)
            trades = res.to_frame()
            trades["variant"] = name
            trades["window"] = spec["label"]
            all_trades.append(trades)
            in_pos = time_in_position_sec(res.entry_ts, res.exit_ts, spec["start"], spec["end"])
            m = metrics(trades, in_pos, total_sec)
            rows.append({"variant": name, "window": spec["label"],
                         "duration_days": spec["duration_days"],
                         "regime_return": spec["regime_return"], **m})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(rows)
    per_window.to_csv(OUT / f"s1_rsi15_{regime}_per_window.csv", index=False)
    trades_all = pd.concat(all_trades, ignore_index=True)
    trades_all.to_csv(OUT / f"s1_rsi15_{regime}_trades.csv", index=False)

    total_days = sum(s["days"] for s in specs)
    agg_rows = []
    for name, g in trades_all.groupby("variant"):
        # order windows chronologically before building the PnL curve
        g = g.sort_values("entry_ts")
        in_pos_sec = sum(
            r.time_in_pos_pct / 100.0 * r.duration_days * 86400
            for r in per_window[per_window.variant == name].itertuples())
        m = metrics(g, in_pos_sec, total_days * 86400)
        pos = int((per_window[(per_window.variant == name)]["net"] > 0).sum())
        agg_rows.append({"variant": name, "windows": len(specs), "days": total_days,
                         "positive_windows": pos, **m})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(OUT / f"s1_rsi15_{regime}_aggregate.csv", index=False)

    fee_rows = []
    for name, g in trades_all.groupby("variant"):
        for fee in (0, 2, 5.5, 16):
            pnl = g.pnl_pct.to_numpy(float) + (0.32 - 0.02 * fee)
            fee_rows.append({"variant": name, "fee_bps": fee, "trades": len(g),
                             "net": round(float(pnl.sum()), 2)})
    pd.DataFrame(fee_rows).to_csv(OUT / f"s1_rsi15_{regime}_fee.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print("\n=== aggregate ===")
    print(agg.to_string(index=False))
    print("\n=== per window (net %) ===")
    print(per_window.pivot(index="window", columns="variant", values="net").to_string())


if __name__ == "__main__":
    main()
