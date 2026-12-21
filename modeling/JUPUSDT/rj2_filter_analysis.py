#!/usr/bin/env python3
"""JUPUSDT RJ2 — entry filters against strong long trends (short entries).

RJ2 is a different strategy: short inside the daily `rebound` regime,
interval 60s / W360 / sigma 3, RSI>50 5m, TP 6% / SL 0.75%.
We test:
  * the SC2 4h-RSI filter `skip if 4h RSI14 < 35` (does NOT help RJ2);
  * strong-long-trend filters for short entries: 4h RSI14 > 65/70,
    1h RSI14 > 74/75/76, plus event study for other trend features.

Outputs (modeling/JUPUSDT):
  rj2_event_study.csv
  rj2_filter_backtest.csv
  rj2_filter_windows.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))
sys.path.insert(0, str(ROOT / "modeling/JUPUSDT"))

from filter_analysis import (  # noqa: E402
    DATA, GAP, REGIME, SL, TP, features_for_signals, metrics, short_periods,
)
from generate_portfolio import (  # noqa: E402
    bars15, compute_pfd_components, compute_regime_features,
    compute_signals_from_components, mask_ts, regime_intervals,
)
from limit_model import simulate_market  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import aggregate_intervals  # noqa: E402

OUT = Path(__file__).resolve().parent


def rebound_periods() -> list[tuple[int, int, str]]:
    rp = pd.read_csv(REGIME, parse_dates=["start", "end"])
    reb = rp[rp.regime == "rebound"]
    out = []
    for r in reb.itertuples():
        s = int(pd.Timestamp(r.start, tz="UTC").value // 1_000_000)
        e = int((pd.Timestamp(r.end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        label = f"{pd.Timestamp(r.start).strftime('%Y-%m-%d')}..{pd.Timestamp(r.end).strftime('%Y-%m-%d')}"
        out.append((s, e, label))
    return out


def main() -> None:
    df = load_aggregated_1s(str(DATA))
    arrays = df_to_arrays(df)
    gap = np.flatnonzero(np.diff(arrays["ts"]) > GAP * 1000)

    dint = aggregate_intervals(df, 60)
    ts = dint["close_last_ts"].to_numpy(np.int64)
    px = dint["close_last"].to_numpy(float)
    comp = compute_pfd_components(dint, 360, "vwap", max_gap_sec=GAP)
    reg = compute_regime_features(dint, comp, price_source="vwap",
                                  autocorr_window=0, vol_window=0, max_gap_sec=GAP)
    sig = compute_signals_from_components(
        dint, comp, 3.0, signal_mode="reversal", confirm_intervals=1,
        trend_ema_span=0, trend_filter_mode="aligned", direction="short",
        pz_weight=1.0, intz_weight=1.0,
        trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
        autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
        autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
        vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"), vol24_max=0.0,
        vol1h_max=0.0, volspike_max=0.0, vol24=reg.get("vol24"),
        vol1h=reg.get("vol1h"), volspike=reg.get("volspike"),
    )
    bt, bv = bars15(df, 5)
    ct = bt + 5 * 60_000
    idx = np.searchsorted(ct, ts, side="right") - 1
    rsi5 = np.full(len(ts), np.nan)
    ok = idx >= 0
    rsi5[ok] = bv[idx[ok]]
    sig = np.where(np.isfinite(rsi5) & (rsi5 > 50), sig, 0)
    sig = np.where(mask_ts(ts, regime_intervals("JUPUSDT", "rebound")), sig, 0)
    nz = sig != 0
    s_ts, s_dir, s_px = ts[nz], sig[nz].astype(np.int8), px[nz]
    feat = features_for_signals(df, s_ts)
    print(f"RJ2 signals={len(s_ts)}", flush=True)

    base = simulate_market(s_ts, s_dir, s_px, arrays, gap, tp=TP, sl=SL)
    merged = base.merge(feat, left_on="entry_ts", right_on="ts", how="left")

    # ---- event study ----
    rows = []
    event_rules = [
        ("SC2 rule: 4h RSI14 < 35", merged.h4_rsi14 < 35),
        ("4h RSI14 > 65", merged.h4_rsi14 > 65),
        ("4h RSI14 > 70", merged.h4_rsi14 > 70),
        ("1h RSI14 > 70", merged.h1_rsi14 > 70),
        ("1h RSI14 > 74", merged.h1_rsi14 > 74),
        ("1h RSI14 > 75", merged.h1_rsi14 > 75),
        ("1h RSI14 > 76", merged.h1_rsi14 > 76),
        ("1h ret24 > +10%", merged.h1_ret_24 > 0.10),
        ("1h ret72 > +15%", merged.h1_ret_72 > 0.15),
        ("1d ret3 > +15%", merged.ret_3d_5m > 0.15),
        ("1h px > EMA50 +5%", merged.h1_dist_ema50 > 0.05),
    ]
    for rule, mask in event_rules:
        ex, keep = merged[mask], merged[~mask]
        rows.append(dict(
            rule=rule, cut_n=len(ex),
            cut_tp=int((ex.exit_type == "tp").sum()),
            cut_sl=int((ex.exit_type == "sl").sum()),
            cut_timeout=int((ex.exit_type == "timeout").sum()),
            cut_net=round(float(ex.pnl_pct.sum()), 2),
            keep_n=len(keep), keep_tp=int((keep.exit_type == "tp").sum()),
            keep_net=round(float(keep.pnl_pct.sum()), 2),
        ))
    pd.DataFrame(rows).to_csv(OUT / "rj2_event_study.csv", index=False)

    # ---- proper filtered backtests ----
    filters = {
        "baseline": np.ones(len(s_ts), dtype=bool),
        "4h RSI14 < 35": ~(feat.h4_rsi14 < 35).to_numpy(),
        "4h RSI14 > 65": ~(feat.h4_rsi14 > 65).to_numpy(),
        "4h RSI14 > 70": ~(feat.h4_rsi14 > 70).to_numpy(),
        "1h RSI14 > 74": ~(feat.h1_rsi14 > 74).to_numpy(),
        "1h RSI14 > 75": ~(feat.h1_rsi14 > 75).to_numpy(),
        "1h RSI14 > 76": ~(feat.h1_rsi14 > 76).to_numpy(),
    }
    periods = rebound_periods()

    def period_label(ts_ms: int) -> str:
        for s, e, label in periods:
            if s <= ts_ms <= e:
                return label
        return "outside"

    bt_rows, window_rows = [], []
    for name, mask in filters.items():
        t = simulate_market(s_ts[mask], s_dir[mask], s_px[mask], arrays, gap,
                            tp=TP, sl=SL)
        t["year"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year
        t["label"] = t.entry_ts.map(period_label)
        bt_rows.append(dict(filter=name, scope="all", **metrics(t)))
        for year, part in t.groupby("year"):
            bt_rows.append(dict(filter=name, scope=f"year_{int(year)}", **metrics(part)))
        for _, _, label in periods:
            window_rows.append(dict(filter=name, window=label,
                                    **metrics(t[t.label == label])))
    pd.DataFrame(bt_rows).to_csv(OUT / "rj2_filter_backtest.csv", index=False)
    pd.DataFrame(window_rows).to_csv(OUT / "rj2_filter_windows.csv", index=False)
    print("wrote", OUT / "rj2_event_study.csv")
    print("wrote", OUT / "rj2_filter_backtest.csv")
    print("wrote", OUT / "rj2_filter_windows.csv")


if __name__ == "__main__":
    main()
