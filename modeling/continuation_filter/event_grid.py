#!/usr/bin/env python3
"""Event study grid: block entries after price already moved far in trade direction."""
from __future__ import annotations

import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SYMS = [
    "1000PEPEUSDT", "ADAUSDT", "BCHUSDT", "BTCUSDT", "DOGEUSDT",
    "DOTUSDT", "ETHUSDT", "JUPUSDT", "MNTUSDT", "NEARUSDT",
    "OPUSDT", "XRPUSDT", "ZROUSDT",
]

RET_HORIZONS = [15, 30, 60, 120, 240, 480, 720, 1440, 2880, 4320, 10080]
TFS = ["5m", "15m", "30m", "1h", "2h", "4h", "8h", "1d"]
STRETCH_TFS = ["5m", "15m", "30m", "1h", "2h", "4h", "8h", "1d"]
STRETCH_EMAS = [20, 50]
BOLL_TFS = ["15m", "30m", "1h", "2h", "4h", "1d"]
BOLL_N = [20, 50]
WINDOWS = [60, 240, 720, 1440, 4320, 10080]
STREAK_TFS = ["5m", "15m", "30m", "1h"]

# absolute threshold grids (same magnitudes for long/short)
RET_THS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
RSI_THS = [60, 65, 70, 75, 80]  # short mirrored: 40,35,30,25,20
ATR_THS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
PCT_THS = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
BOLL_THS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
EXC_THS = [0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
RANGE_THS = [0.70, 0.80, 0.90, 0.95, 0.99]
STREAK_THS = [2, 3, 4, 5, 6]


def build_specs(direction: int):
    """Return list of (family, feature, tf, param, threshold, op)."""
    specs = []
    sgn = 1 if direction > 0 else -1
    # returns
    for h in RET_HORIZONS:
        for mag in RET_THS:
            specs.append(("return", f"ret_{h}m", "5m", f"horizon={h}m",
                          sgn * mag, ">" if sgn > 0 else "<"))
    # RSI
    for tf in TFS:
        for th in RSI_THS:
            th2 = th if sgn > 0 else (100 - th)
            specs.append(("rsi", f"rsi14_{tf}", tf, f"rsi_th={th2}",
                          th2, ">" if sgn > 0 else "<"))
    # ATR stretch
    for tf in STRETCH_TFS:
        for ema in STRETCH_EMAS:
            for mag in ATR_THS:
                specs.append(("atr_stretch", f"atr_stretch_{tf}_ema{ema}", tf,
                              f"ema={ema}", sgn * mag, ">" if sgn > 0 else "<"))
    # pct stretch
    for tf in STRETCH_TFS:
        for ema in STRETCH_EMAS:
            for mag in PCT_THS:
                specs.append(("pct_stretch", f"pct_stretch_{tf}_ema{ema}", tf,
                              f"ema={ema}", sgn * mag, ">" if sgn > 0 else "<"))
    # Bollinger z
    for tf in BOLL_TFS:
        for n in BOLL_N:
            for mag in BOLL_THS:
                specs.append(("boll_z", f"boll_z_{tf}_n{n}", tf,
                              f"n={n}", sgn * mag, ">" if sgn > 0 else "<"))
    # runup (long) or drawdown (short), from rolling low/high
    for w in WINDOWS:
        feature = f"runup_{w}m" if sgn > 0 else f"drawdown_{w}m"
        for mag in EXC_THS:
            specs.append(("runup" if sgn > 0 else "drawdown", feature, "5m",
                          f"window={w}m", sgn * mag, ">" if sgn > 0 else "<"))
    # range position
    for w in WINDOWS:
        for th in RANGE_THS:
            th2 = th if sgn > 0 else (1.0 - th)
            specs.append(("range_pos", f"range_pos_{w}m", "5m",
                          f"window={w}m", th2, ">" if sgn > 0 else "<"))
    # streak
    for tf in STREAK_TFS:
        feature = f"streak_up_{tf}" if sgn > 0 else f"streak_dn_{tf}"
        for k in STREAK_THS:
            specs.append(("streak", feature, tf, f"min_bars={k}", k, ">="))
    return specs


def main() -> None:
    base = pd.read_csv(OUT / "baseline_trades.csv")
    rows = []
    t0 = time.time()
    for sym in SYMS:
        sf = pd.read_csv(OUT / f"{sym}_signal_features.csv")
        b = base[base.symbol == sym].copy()
        for cfg, g in b.groupby("config"):
            sfc = sf[sf["config"] == cfg].drop(columns=["config"])
            merged = g.merge(sfc, left_on="entry_ts", right_on="ts", how="left")
            if len(merged) != len(g):
                raise RuntimeError("merge changed rows")
            direction = int(merged.direction.iloc[0])
            n = len(merged)
            for family, feature, tf, param, th, op in build_specs(direction):
                if feature not in merged.columns:
                    continue
                v = merged[feature].to_numpy(float)
                with np.errstate(invalid="ignore"):
                    if op == ">": m = np.isfinite(v) & (v > th)
                    elif op == "<": m = np.isfinite(v) & (v < th)
                    elif op == ">=": m = np.isfinite(v) & (v >= th)
                    else: raise ValueError(op)
                ex = merged[m]; keep = merged[~m]
                row = dict(symbol=sym, config=cfg, direction=direction, family=family,
                           feature=feature, tf=tf, param=param, threshold=th, op=op,
                           n_total=n, cut_n=int(m.sum()),
                           cut_pct=round(float(m.mean() * 100), 1))
                if len(ex):
                    cp = ex.pnl_pct.to_numpy(float); kp = keep.pnl_pct.to_numpy(float)
                    row.update(
                        cut_tp=int((ex.exit_type == "tp").sum()),
                        cut_sl=int((ex.exit_type == "sl").sum()),
                        cut_timeout=int((ex.exit_type == "timeout").sum()),
                        cut_win=int((cp > 0).sum()),
                        cut_net=round(float(cp.sum()), 2),
                        cut_mean=round(float(cp.mean()), 3),
                    )
                    if len(cp) >= 2 and len(kp) >= 2:
                        row["p_ttest"] = float(stats.ttest_ind(cp, kp, equal_var=False,
                                                              alternative="less").pvalue)
                        row["p_mwu"] = float(stats.mannwhitneyu(cp, kp,
                                                               alternative="less").pvalue)
                    else:
                        row["p_ttest"] = np.nan; row["p_mwu"] = np.nan
                else:
                    row.update(cut_tp=0, cut_sl=0, cut_timeout=0, cut_win=0,
                               cut_net=0.0, cut_mean=np.nan, p_ttest=np.nan, p_mwu=np.nan)
                row["keep_n"] = len(keep)
                row["keep_tp"] = int((keep.exit_type == "tp").sum())
                row["keep_net"] = round(float(keep.pnl_pct.sum()), 2) if len(keep) else 0.0
                y = pd.to_datetime(ex.exit_ts, unit="ms", utc=True).dt.year
                for yr in (2024, 2025, 2026):
                    ey = ex[y == yr]
                    row[f"cut_{yr}_n"] = len(ey)
                    row[f"cut_{yr}_net"] = round(float(ey.pnl_pct.sum()), 2) if len(ey) else 0.0
                    row[f"cut_{yr}_tp"] = int((ey.exit_type == "tp").sum()) if len(ey) else 0
                rows.append(row)
        print(sym, "done", round(time.time()-t0, 1), flush=True)
    ev = pd.DataFrame(rows)
    ev.to_csv(HERE / "events_continuation.csv", index=False)
    print("saved", HERE / "events_continuation.csv", ev.shape, flush=True)


if __name__ == "__main__":
    main()
