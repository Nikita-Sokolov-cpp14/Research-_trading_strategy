#!/usr/bin/env python3
"""Per-pair regime screening on 60s bars.

For each regime:
  * take up to two longest regime windows as walk-forward selection windows;
  * run the reduced grid WF (both directions) on each and pool the test folds;
  * validate candidates (WF-selected configs + strict/soft filters) on the
    OTHER regime windows, excluding both selection windows;
  * keep the better selection window as the regime verdict.

Usage:
    PYTHONPATH=. python3 research/multi_pair/screen_pair.py SOLUSDT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    TMP, bounds, load_pair, metrics, wf_settings, window, write_config, write_csv,
)
from pfd_optimizer.backtest import run_backtest  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals, compute_pfd_components, compute_regime_features,
    compute_signals_from_components,
)
from pfd_optimizer.walk_forward import optimize  # noqa: E402

RES = HERE / "results"
KEYS = ["interval_sec", "window_size", "sigma", "signal_mode", "pz_weight",
        "intz_weight", "confirm_intervals", "take_profit", "stop_loss", "direction"]
REGIMES = ["long", "short", "flat", "rebound"]
MAX_CAND = 32
MAX_OOS = 10
FEE = 16.0
GAP = 3600


def pool_folds(m: pd.DataFrame) -> pd.DataFrame:
    def one(g):
        n = int(g.test_num_trades.sum())
        gp = (g.test_num_trades * g.test_win_rate * g.test_avg_win_pct.clip(lower=0)).sum()
        gl = (g.test_num_trades * (1 - g.test_win_rate) * g.test_avg_loss_pct.abs()).sum()
        net = g.test_net_pnl_pct.sum()
        return pd.Series({
            "trades": n, "net": net, "expectancy": net / n if n else np.nan,
            "win_rate": (g.test_num_trades * g.test_win_rate).sum() / n * 100 if n else np.nan,
            "pf": gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0),
            "dd": g.test_max_drawdown_pct.max(),
            "max_losses": int(g.test_max_consecutive_losses.max()),
            "pos_folds": int((g.test_net_pnl_pct > 0).sum()),
        })
    return m.groupby(KEYS).apply(one, include_groups=False).reset_index()


def signal_for(cand, win_df, cache):
    key = (int(cand.interval_sec), int(cand.window_size))
    if key not in cache:
        dint = aggregate_intervals(win_df, int(cand.interval_sec))
        comp = compute_pfd_components(dint, int(cand.window_size), "vwap", max_gap_sec=GAP)
        reg = compute_regime_features(dint, comp, price_source="vwap",
                                      autocorr_window=0, vol_window=0, max_gap_sec=GAP)
        cache[key] = (dint, comp, reg)
    dint, comp, reg = cache[key]
    skey = (int(cand.interval_sec), int(cand.window_size), float(cand.sigma),
            cand.signal_mode, float(cand.pz_weight), float(cand.intz_weight),
            int(cand.confirm_intervals), cand.direction)
    if skey not in cache:
        cache[skey] = compute_signals_from_components(
            dint, comp, float(cand.sigma), signal_mode=cand.signal_mode,
            confirm_intervals=int(cand.confirm_intervals), trend_ema_span=0,
            trend_filter_mode="aligned", direction=cand.direction,
            pz_weight=float(cand.pz_weight), intz_weight=float(cand.intz_weight),
            trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
            autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
            autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
            vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"),
            vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
            vol24=reg.get("vol24"), vol1h=reg.get("vol1h"),
            volspike=reg.get("volspike"))
    return cache[skey], dint


def validate(cands: pd.DataFrame, win_df: pd.DataFrame, start_ms: int, end_ms: int,
             label: str) -> pd.DataFrame:
    arrays = df_to_arrays(win_df)
    cache = {}
    rows = []
    for c in cands.itertuples():
        sig, dint = signal_for(c, win_df, cache)
        ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(float)
        res = run_backtest(ts, sig.astype(np.int8), px, arrays,
                           float(c.take_profit), float(c.stop_loss), 172800,
                           FEE, True, start_ts=start_ms, end_ts=end_ms, max_gap_sec=GAP)
        t = res.to_frame()
        if t.empty:
            continue
        t["cfg"] = c.Index
        t["year"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
        t["window"] = label
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def clean(d: dict) -> dict:
    keep = ("net", "trades", "positive_windows", "windows", "worst_window",
            "net_2026", "pf", "max_losses", "dd", "interval_sec", "window_size",
            "sigma", "signal_mode", "pz_weight", "intz_weight",
            "confirm_intervals", "take_profit", "stop_loss", "direction")
    out = {}
    for k, v in d.items():
        if k not in keep:
            continue
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.str_,)):
            out[k] = str(v)
        else:
            out[k] = v
    return out


def run_selection(pair, df, p, sel, oos, out_dir) -> dict | None:
    wf = wf_settings(int(sel.duration_days))
    if wf is None:
        return None
    tag = f"{sel.regime}_{pd.Timestamp(sel.start):%Y%m%d}_{pd.Timestamp(sel.end):%Y%m%d}"
    sel_csv = out_dir / f"{tag}.csv"
    write_csv(window(df, sel.start, sel.end, 0, 0), sel_csv)
    cfg_path = out_dir / f"{tag}.yaml"
    write_config(cfg_path, wf)
    wf_dir = out_dir / f"wf_{tag}"
    optimize(str(cfg_path), str(sel_csv), str(wf_dir))
    m = pd.read_csv(wf_dir / "all_configs_test_metrics.csv")
    pooled = pool_folds(m)
    try:
        fold_best = pd.read_csv(wf_dir / "results_per_fold.csv")
        cand_wf = pooled.merge(fold_best[KEYS].drop_duplicates(), on=KEYS, how="inner")
    except Exception:  # noqa: BLE001
        cand_wf = pooled.iloc[0:0]
    strict = pooled[(pooled.trades >= 6) & (pooled.net > 0) & (pooled.pf >= 1.2) &
                    (pooled.max_losses <= 4)]
    # one best config per family keeps the OOS test diverse instead of only
    # the most overfit top-net configs
    pool_pos = pooled[(pooled.trades >= 4) & (pooled.net > 0)].copy()
    pool_pos["family"] = (pool_pos.interval_sec.astype(int).astype(str) + "_" +
                          pool_pos.window_size.astype(int).astype(str) + "_" +
                          pool_pos.signal_mode + "_" + pool_pos.direction)
    fam = pool_pos.sort_values("net", ascending=False).groupby("family").head(1)
    cand = pd.concat([cand_wf, fam, strict.sort_values("net", ascending=False).head(6)])
    cand = cand.drop_duplicates(subset=KEYS).head(MAX_CAND)
    if cand.empty:
        return {"sel": tag, "sel_days": int(sel.duration_days),
                "wf_test_net": round(float(pooled.net.max()), 2), "candidates": 0}

    parts = []
    for o in oos.itertuples():
        wdf = window(df, o.start, o.end, 4, 2)
        if wdf.empty:
            continue
        s_ms, e_ms = bounds(o.start, o.end)
        v = validate(cand, wdf, s_ms, e_ms, f"{pd.Timestamp(o.start):%Y-%m-%d}")
        if not v.empty:
            parts.append(v)
    if not parts:
        return {"sel": tag, "skip": "no oos data"}
    trades = pd.concat(parts, ignore_index=True)
    trades.to_csv(out_dir / f"{tag}_oos_trades.csv", index=False)

    rows = []
    for idx, g in trades.groupby("cfg"):
        mtr = metrics(g)
        w = g.groupby("window").pnl_pct.sum()
        rows.append({"cfg": idx, **mtr, "positive_windows": int((w > 0).sum()),
                     "windows": int(len(w)), "worst_window": round(float(w.min()), 2),
                     "net_2026": round(float(g[g.year == 2026].pnl_pct.sum()), 2)})
    agg = pd.DataFrame(rows)
    cand2 = cand.reset_index().rename(columns={"index": "cfg"})
    cand2 = cand2.rename(columns={c: f"wf_{c}" for c in
                                  ["net", "trades", "pf", "dd", "max_losses",
                                   "pos_folds", "expectancy", "win_rate"]})
    agg = agg.merge(cand2, on="cfg", how="left").sort_values("net", ascending=False)
    agg.to_csv(out_dir / f"{tag}_agg.csv", index=False)

    stable = agg[(agg.net_2026 > 0) &
                 (agg.positive_windows >= 0.5 * agg.windows.clip(lower=1))]
    if stable.empty:
        stable = agg[agg.net_2026 > 0]
    best = (stable.iloc[0] if not stable.empty else agg.iloc[0]).to_dict()
    b26 = agg.sort_values("net_2026", ascending=False).iloc[0].to_dict()
    sel_keys = cand_wf[KEYS].drop_duplicates().to_dict("records") if len(cand_wf) else []
    return {
        "sel": tag, "sel_days": int(sel.duration_days),
        "oos_windows": int(len(oos)), "oos_days": int(oos.duration_days.sum()),
        "wf_test_net": round(float(pooled.net.max()), 2),
        "candidates": int(len(cand)),
        "wf_selected": [{k: (int(v) if isinstance(v, (np.integer,)) else
                             float(v) if isinstance(v, (np.floating,)) else v)
                         for k, v in row.items()} for row in sel_keys],
        "best_stable": clean(best), "best_2026": clean(b26),
    }


def main() -> None:
    pair = sys.argv[1]
    out_dir = TMP / pair
    out_dir.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    df = load_pair(pair)
    periods = pd.read_csv(HERE / "regimes" / f"{pair}_periods.csv", parse_dates=["start", "end"])
    result = {"pair": pair, "data_end": str(pd.to_datetime(df.ts.iloc[-1], unit="ms", utc=True)),
              "regimes": {}}

    for regime in REGIMES:
        p = periods[periods.regime == regime].sort_values("duration_days", ascending=False)
        p = p[p.duration_days >= 5]
        if len(p) < 2:
            result["regimes"][regime] = {"skip": "not enough periods"}
            continue
        sels = p[p.duration_days >= 14].head(2)
        sel_ids = set(sels.index)
        oos = p[~p.index.isin(sel_ids)].head(MAX_OOS)
        if sels.empty or oos.empty:
            result["regimes"][regime] = {"skip": "no long selection or no oos"}
            continue
        runs = []
        for _, sel in sels.iterrows():
            try:
                r = run_selection(pair, df, p, sel, oos, out_dir)
                if r:
                    runs.append(r)
            except Exception as exc:  # noqa: BLE001
                runs.append({"sel": str(sel.start), "skip": f"failed: {exc}"})
        if not runs:
            result["regimes"][regime] = {"skip": "all selections failed"}
            continue
        valid = [r for r in runs if r.get("best_stable")]
        if valid:
            best_run = max(valid, key=lambda r: (r["best_stable"]["net_2026"] > 0,
                                                 r["best_stable"]["net"]))
        else:
            best_run = runs[0]
        result["regimes"][regime] = {"runs": runs, **{k: v for k, v in best_run.items()
                                                      if k not in ("runs",)}}
        b = best_run.get("best_stable", {})
        print(f"{pair} {regime}: sel={best_run.get('sel')} oos={best_run.get('oos_windows')}w "
              f"best_net={b.get('net')} 2026={b.get('net_2026')}", flush=True)

    (RES / f"{pair}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
