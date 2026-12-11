#!/usr/bin/env python3
"""Coverage with each config applied ONLY inside its intended regime."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import (DAY_MS, END, IN, MIN_MS, OUT, START, write_svg)

REGIME_MAP = {
    "BTC_F1t3": ("BTCUSDT", "flat"),
    "BTC_S1": ("BTCUSDT", "short"),
    "ETH_V5_tp7": ("ETHUSDT", "short"),
    "DOGE_R1": ("DOGEUSDT", "rebound"),
    "DOGE_S1": ("DOGEUSDT", "short"),
    "MNT_FL1": ("MNTUSDT", "flat"),
    "MNT_RB3": ("MNTUSDT", "rebound"),
    "OP_FS1": ("OPUSDT", "flat"),
    "OP_RS1": ("OPUSDT", "rebound"),
    "PEPE_F1": ("1000PEPEUSDT", "flat"),
}
REGIME_FILES = {
    "BTCUSDT": Path("research/BTCUSDT/out/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
    "ETHUSDT": Path("research/ETHUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
    "DOGEUSDT": Path("research/DOGEUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
    "MNTUSDT": Path("research/MNTUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
    "OPUSDT": Path("research/OPUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
    "1000PEPEUSDT": Path("research/1000PEPEUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"),
}


def intervals(symbol: str, regime: str) -> list[tuple[int, int]]:
    d = pd.read_csv(REGIME_FILES[symbol], parse_dates=["start", "end"])
    d = d[d.regime == regime]
    out = []
    for r in d.itertuples():
        s = int(pd.Timestamp(r.start, tz="UTC").value // 1_000_000)
        e = int((pd.Timestamp(r.end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        out.append((max(s, START), min(e, END)))
    return [(s, e) for s, e in out if e > s]


def mask_entries(entries: np.ndarray, ints: list[tuple[int, int]]) -> np.ndarray:
    if not ints:
        return np.zeros(len(entries), dtype=bool)
    st = np.array([s for s, _ in ints])
    en = np.array([e for _, e in ints])
    idx = np.searchsorted(st, entries, side="right") - 1
    ok = idx >= 0
    ok[ok] &= entries[ok] <= en[idx[ok]]
    return ok


def add_intervals(diff: np.ndarray, grid: np.ndarray, ints: list[tuple[int, int]]) -> None:
    for s, e in ints:
        i0 = int(np.searchsorted(grid, s, "left"))
        i1 = int(np.searchsorted(grid, e, "right"))
        if i1 > i0:
            diff[i0] += 1
            diff[min(i1, len(grid))] -= 1


def main() -> None:
    frames = [pd.read_csv(f) for f in sorted(IN.glob("*_trades.csv"))]
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.entry_ts >= START) & (t.entry_ts <= END)].copy()
    t["exit_ts"] = t.exit_ts.clip(upper=END)

    t["drop"] = False
    intervals_by_cfg = {}
    for cfg, g in t.groupby("config"):
        sym, reg = REGIME_MAP[cfg]
        ints = intervals(sym, reg)
        intervals_by_cfg[cfg] = ints
        m = mask_entries(g.entry_ts.to_numpy(np.int64), ints)
        t.loc[g.index[~m], "drop"] = True
    t = t[~t.get("drop", False).fillna(False).astype(bool)].copy()
    t["symbol"] = t.config.str.split("_").str[0]

    grid = np.arange(START, END, MIN_MS, dtype=np.int64)
    total_diff = np.zeros(len(grid) + 1, dtype=np.int32)
    active_diff = np.zeros(len(grid) + 1, dtype=np.int16)
    per_config = {}
    for cfg, ints in intervals_by_cfg.items():
        g = t[t.config == cfg]
        diff = np.zeros(len(grid) + 1, dtype=np.int16)
        s = np.searchsorted(grid, g.entry_ts.to_numpy(), side="left")
        e = np.searchsorted(grid, g.exit_ts.to_numpy(), side="right")
        np.add.at(diff, s, 1)
        np.add.at(diff, np.minimum(e, len(grid)), -1)
        per_config[cfg] = np.cumsum(diff[:-1])
        total_diff += diff
        add_intervals(active_diff, grid, ints)
    count = np.cumsum(total_diff[:-1])
    active = np.cumsum(active_diff[:-1]) > 0

    minutes = len(grid)
    share = {int(k): round(float(v) / minutes * 100, 2)
             for k, v in pd.Series(count).value_counts().sort_index().items()}
    metrics = {
        "period": {"start": str(pd.Timestamp(START, unit="ms", tz="UTC")),
                   "end": str(pd.Timestamp(END, unit="ms", tz="UTC")),
                   "days": round(minutes * MIN_MS / DAY_MS, 1)},
        "note": "конфиги применяются только внутри своих режимов",
        "overall": {
            "share_any_pct": round(float((count > 0).mean()) * 100, 2),
            "mean_open": round(float(count.mean()), 3),
            "max_open": int(count.max()),
            "minutes": int(minutes),
        },
        "active": {
            "share_of_time_pct": round(float(active.mean()) * 100, 2),
            "share_any_within_active_pct": round(float((count[active] > 0).mean()) * 100, 2),
            "mean_open_within_active": round(float(count[active].mean()), 3),
        },
        "share_by_count_pct": share,
        "per_config": {},
        "per_symbol": {},
        "portfolio": {},
    }

    for cfg, g in t.groupby("config"):
        pnl = g.sort_values("exit_ts").pnl_pct.to_numpy(float)
        best = cur = 0
        for v in pnl:
            if v < 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        eq = np.r_[0.0, np.cumsum(pnl)]
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
        cfg_active = np.zeros(len(grid), dtype=bool)
        tmp = np.zeros(len(grid) + 1, dtype=np.int16)
        add_intervals(tmp, grid, intervals_by_cfg[cfg])
        cfg_active = np.cumsum(tmp[:-1]) > 0
        metrics["per_config"][cfg] = {
            "trades": int(len(g)),
            "regime": REGIME_MAP[cfg][1],
            "share_in_position_full_pct": round(float(per_config[cfg].mean()) * 100, 2),
            "share_in_position_regime_pct": round(
                float(per_config[cfg][cfg_active].mean()) * 100, 2) if cfg_active.any() else 0.0,
            "net_pct": round(float(pnl.sum()), 2),
            "max_dd_pct": round(dd, 2),
            "max_consec_losses": int(best),
            "avg_hold_h": round(float(g.hold_sec.mean()) / 3600, 2),
            "largest_loss_pct": round(float(pnl.min()), 2),
        }

    for sym in sorted({c.split("_")[0] for c in per_config}):
        cfgs = [c for c in per_config if c.split("_")[0] == sym]
        stack = np.vstack([per_config[c] for c in cfgs])
        anypos = (stack > 0).any(axis=0)
        sym_active = np.zeros(len(grid), dtype=bool)
        tmp = np.zeros(len(grid) + 1, dtype=np.int16)
        for c in cfgs:
            add_intervals(tmp, grid, intervals_by_cfg[c])
        sym_active = np.cumsum(tmp[:-1]) > 0
        metrics["per_symbol"][sym] = {
            "configs": cfgs,
            "share_any_pct": round(float(anypos.mean()) * 100, 2),
            "mean_open": round(float(stack.sum(axis=0).mean()), 3),
            "max_open": int(stack.sum(axis=0).max()),
            "trades": int(sum(metrics["per_config"][c]["trades"] for c in cfgs)),
            "share_any_within_regime_pct": round(float(anypos[sym_active].mean()) * 100, 2),
        }

    p = t.sort_values("exit_ts")
    pnl = p.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd_series = np.maximum.accumulate(eq) - eq
    i_end = int(dd_series.argmax())
    i_start = int(np.argmax(eq[:i_end + 1]))
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    metrics["portfolio"] = {
        "trades": int(len(p)),
        "net_pct": round(float(pnl.sum()), 2),
        "max_drawdown_pct": round(float(dd_series.max()), 2),
        "dd_peak_ts": str(pd.Timestamp(int(p.exit_ts.iloc[i_start]), unit="ms", tz="UTC")),
        "dd_trough_ts": str(pd.Timestamp(int(p.exit_ts.iloc[i_end]), unit="ms", tz="UTC")),
        "max_consec_losses": int(best),
        "largest_single_loss_pct": round(float(pnl.min()), 2),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
    }

    days = pd.date_range(pd.Timestamp(START, unit="ms", tz="UTC").floor("D"),
                         pd.Timestamp(END, unit="ms", tz="UTC").floor("D"), freq="D")
    n = len(days)
    padded = np.zeros(n * 1440, dtype=np.int64)
    padded[: min(len(count), len(padded))] = count[: len(padded)]
    arr = padded.reshape(n, 1440)
    daily = pd.DataFrame({"date": days, "max_open": arr.max(axis=1),
                          "mean_open": arr.mean(axis=1),
                          "share_any": (arr > 0).mean(axis=1) * 100})
    daily.to_csv(OUT / "coverage_regime_daily.csv", index=False)

    presence = {}
    for cfg, g in t.groupby("config"):
        pres = np.zeros(n, dtype=bool)
        for r in g.itertuples():
            d0 = (int(r.entry_ts) - START) // DAY_MS
            d1 = (int(r.exit_ts) - START) // DAY_MS
            pres[max(0, int(d0)): min(n, int(d1) + 1)] = True
        presence[cfg] = pres

    (OUT / "coverage_regime_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float))
    write_svg(daily, presence, count, metrics, days, name="coverage_regime")
    print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["active"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["portfolio"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
