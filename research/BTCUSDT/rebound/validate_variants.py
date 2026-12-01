#!/usr/bin/env python3
"""Out-of-sample validation of long-regime candidates.

Runs the same PFD pipeline as walk_forward.optimize on every `long` regime
window (with 4-day warm-up) and aggregates the trades.

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/long/validate_variants.py [candidates|candidates_relaxed]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals,
    compute_pfd_components,
    compute_regime_features,
    compute_signals_from_components,
)

HERE = Path(__file__).resolve().parent
WINDOW_DIR = Path("/tmp/opencode/regime_windows")
OUT = HERE / "results"
TARGET = "rebound_20260412_20260503"
TARGET_EXACT = "long_20241101_20241212"
FEE_BPS = 16.0
GAP = 3600
HOLD = 172800
DAY_MS = 86_400_000


def max_consecutive_losses(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def stage_metrics(trades: pd.DataFrame, days: float) -> dict:
    empty = dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                 dd=0.0, max_losses=0, tp=0, sl=0, timeout=0, gap=0,
                 avg_hold_h=0.0, tpm=0.0)
    if trades.empty:
        return empty
    pnl = trades.sort_values("entry_ts")["pnl_pct"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    reasons = trades["exit_reason"].value_counts().to_dict()
    return dict(
        trades=int(len(trades)),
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
        tpm=round(len(trades) / max(days / 30.0, 1e-9), 1),
    )


def window_specs(window_dir: Path) -> list[dict]:
    specs = []
    for f in sorted(window_dir.glob("rebound_*.csv")):
        _, start, end = f.stem.split("_")
        start_ts = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
        end_ts = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=f.stem, file=f, start=start_ts, end=end_ts,
                          days=(end_ts - start_ts + 1) / DAY_MS))
    return specs


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "candidates"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    target = sys.argv[3] if len(sys.argv) > 3 else TARGET
    window_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else WINDOW_DIR
    direction = sys.argv[5] if len(sys.argv) > 5 else "long"
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(out / f"{tag}.csv")
    specs = window_specs(window_dir)
    print(f"windows={len(specs)} candidates={len(cand)} tag={tag}")

    rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        for interval, grp in cand.groupby("interval_sec"):
            dint = aggregate_intervals(df1, int(interval))
            ts = dint["close_last_ts"].to_numpy(np.int64)
            px = dint["close_last"].to_numpy(np.float64)
            comp_cache, regime_cache, signal_cache = {}, {}, {}
            for c in grp.itertuples():
                wkey = (int(c.window_size), "vwap")
                if wkey not in comp_cache:
                    comp_cache[wkey] = compute_pfd_components(
                        dint, int(c.window_size), "vwap", max_gap_sec=GAP)
                comp = comp_cache[wkey]
                skey = (int(c.window_size), float(c.sigma), c.signal_mode,
                        float(c.pz_weight), float(c.intz_weight), int(c.confirm_intervals))
                if skey not in signal_cache:
                    if wkey not in regime_cache:
                        regime_cache[wkey] = compute_regime_features(
                            dint, comp, price_source="vwap", autocorr_window=0,
                            vol_window=0, max_gap_sec=GAP)
                    regime = regime_cache[wkey]
                    signal_cache[skey] = compute_signals_from_components(
                        dint, comp, float(c.sigma),
                        signal_mode=str(c.signal_mode),
                        confirm_intervals=int(c.confirm_intervals),
                        trend_ema_span=0, trend_filter_mode="aligned", direction=direction,
                        pz_weight=float(c.pz_weight), intz_weight=float(c.intz_weight),
                        trend_prices=dint["vwap_last"].to_numpy(np.float64),
                        trend_strength_min=0.0,
                        autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
                        autocorr=regime.get("autocorr"),
                        vol_window=0, vol_ratio_min=0.0, vol_ratio_max=1e9,
                        vol_ratio=regime.get("vol_ratio"),
                        vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
                        vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
                        volspike=regime.get("volspike"),
                    )
                hold = int(getattr(c, "max_hold_sec", HOLD))
                res = run_backtest(
                    ts, signal_cache[skey].astype(np.int8), px, arrays,
                    float(c.take_profit), float(c.stop_loss), hold,
                    FEE_BPS, True,
                    start_ts=spec["start"], end_ts=spec["end"], max_gap_sec=GAP,
                )
                trades = res.to_frame()
                trades["config"] = c.config
                trades["window"] = spec["label"]
                all_trades.append(trades)
                m = stage_metrics(trades, spec["days"])
                rows.append({"config": c.config, "window": spec["label"],
                             "window_days": round(spec["days"], 1),
                             "rr": round(float(c.take_profit) / float(c.stop_loss), 2), **m})
        print(f"done {spec['label']} ({len(df1):,} rows)", flush=True)

    per_window = pd.DataFrame(rows)
    per_window.to_csv(out / f"per_window_{tag}.csv", index=False)

    trades_all = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    if not trades_all.empty:
        trades_all.to_csv(out / f"trades_{tag}.csv", index=False)

    other_days = sum(s["days"] for s in specs if s["label"] != target)
    target_days = next(s["days"] for s in specs if s["label"] == target)
    agg_rows = []
    for cid, g in trades_all.groupby("config"):
        rr = float(per_window.loc[per_window.config == cid, "rr"].iloc[0])
        target_trades = g[g.window == target]
        other = g[g.window != target]
        for label, part, days in (("selection", target_trades, target_days),
                                  ("other_rebound", other, other_days),
                                  ("all_rebound", g, target_days + other_days)):
            agg_rows.append({"config": cid, "scope": label, "rr": rr,
                             **stage_metrics(part, days)})
    agg = pd.DataFrame(agg_rows)
    pw = per_window[per_window.window != target]
    cov = pw.groupby("config").agg(other_windows=("window", "nunique"),
                                   other_pos=("net", lambda s: int((s > 0).sum())))
    agg = agg.merge(cov, on="config", how="left")
    agg.to_csv(out / f"aggregate_{tag}.csv", index=False)

    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print("\n=== aggregate (sorted by all_long net) ===")
    print(agg[agg.scope == "all_rebound"].sort_values("net", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
