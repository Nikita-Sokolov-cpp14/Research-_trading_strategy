#!/usr/bin/env python3
"""Cross-asset correlation: BTC working configs vs ETH short V5.

Inputs (from generate_trades.py):
    /tmp/opencode/corr/btc_trades.csv
    /tmp/opencode/corr/eth_trades.csv

Outputs:
    research/correlation/results/summary.json
    research/correlation/results/daily_pnl.csv
    research/correlation/results/overlap.csv
    research/correlation/results/position_overlap.csv

Usage:
    PYTHONPATH=. python3 research/correlation/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("/tmp/opencode/corr")
OUT = ROOT / "research/correlation/results"
DAY_MS = 86_400_000
MIN_MS = 60_000

THRESHOLDS = {
    "1m": MIN_MS,
    "5m": 5 * MIN_MS,
    "15m": 15 * MIN_MS,
    "1h": 60 * MIN_MS,
    "4h": 4 * 60 * MIN_MS,
    "24h": 24 * 60 * MIN_MS,
}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    btc = pd.read_csv(SRC / "btc_trades.csv")
    eth = pd.read_csv(SRC / "eth_trades.csv")
    for t in (btc, eth):
        for c in ("entry_ts", "exit_ts"):
            t[c] = t[c].astype("int64")
        t["entry_dt"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True)
        t["exit_dt"] = pd.to_datetime(t.exit_ts, unit="ms", utc=True)
        t["day"] = t.exit_dt.dt.floor("D")
    return btc, eth


def corr_stats(a: pd.Series, b: pd.Series) -> dict:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return {"n": int(len(a)), "pearson": float("nan"), "spearman": float("nan")}
    return {
        "n": int(len(a)),
        "pearson": round(float(a.corr(b)), 4),
        "spearman": round(float(a.corr(b, method="spearman")), 4),
    }


def nearest_overlap(eth_entries: np.ndarray, btc_entries: np.ndarray,
                    period: tuple[int, int], n_shuffle: int = 200,
                    seed: int = 7) -> dict:
    """Observed vs circular-shift null for |Δt| <= threshold."""
    out = {}
    rng = np.random.default_rng(seed)
    span = period[1] - period[0]
    for name, w in THRESHOLDS.items():
        obs = 0
        for t in eth_entries:
            i = np.searchsorted(btc_entries, t)
            d = np.inf
            if i < len(btc_entries):
                d = min(d, abs(int(btc_entries[i]) - int(t)))
            if i > 0:
                d = min(d, abs(int(btc_entries[i - 1]) - int(t)))
            obs += int(d <= w)
        null = []
        for _ in range(n_shuffle):
            shift = int(rng.integers(1, span))
            shifted = (btc_entries - period[0] + shift) % span + period[0]
            shifted.sort()
            c = 0
            for t in eth_entries:
                i = np.searchsorted(shifted, t)
                d = np.inf
                if i < len(shifted):
                    d = min(d, abs(int(shifted[i]) - int(t)))
                if i > 0:
                    d = min(d, abs(int(shifted[i - 1]) - int(t)))
                c += int(d <= w)
            null.append(c)
        null = np.array(null)
        out[name] = {
            "observed": obs,
            "share": round(obs / max(len(eth_entries), 1), 3),
            "null_mean": round(float(null.mean()), 1),
            "null_sd": round(float(null.std()), 1),
            "z": round(float((obs - null.mean()) / max(null.std(), 1e-9)), 2),
        }
    return out


def overlap_share(eth_entries: np.ndarray, btc_entries: np.ndarray) -> dict:
    out = {}
    btc_sorted = np.sort(btc_entries)
    for name, w in THRESHOLDS.items():
        c = 0
        for t in eth_entries:
            i = np.searchsorted(btc_sorted, t)
            d = np.inf
            if i < len(btc_sorted):
                d = min(d, abs(int(btc_sorted[i]) - int(t)))
            if i > 0:
                d = min(d, abs(int(btc_sorted[i - 1]) - int(t)))
            c += int(d <= w)
        out[name] = round(c / max(len(eth_entries), 1), 3)
    return out


def make_position_grid(entries: np.ndarray, exits: np.ndarray,
                       grid: np.ndarray) -> np.ndarray:
    diff = np.zeros(len(grid) + 1, dtype=np.int16)
    start = np.searchsorted(grid, entries, side="left")
    end = np.searchsorted(grid, exits, side="right")
    for s, e in zip(start, end):
        diff[s] += 1
        diff[min(e, len(grid))] -= 1
    return np.cumsum(diff[:-1]) > 0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    btc, eth = load()
    start = max(btc.entry_ts.min(), eth.entry_ts.min())
    end = min(btc.exit_ts.max(), eth.exit_ts.max())
    btc = btc[(btc.entry_ts >= start) & (btc.exit_ts <= end)]
    eth = eth[(eth.entry_ts >= start) & (eth.exit_ts <= end)]

    btc_all = btc.copy()
    btc_s1 = btc[btc.config == "S1_rsi15"]
    btc_f1 = btc[btc.config == "F1t3"]

    days = pd.date_range(pd.Timestamp(start, unit="ms", tz="UTC").floor("D"),
                         pd.Timestamp(end, unit="ms", tz="UTC").floor("D"), freq="D")
    daily = pd.DataFrame(index=days)
    for label, frame in (("btc_s1", btc_s1), ("btc_f1", btc_f1),
                         ("btc_all", btc_all), ("eth", eth)):
        daily[label] = frame.groupby("day").pnl_pct.sum().reindex(days, fill_value=0.0)
    daily.index.name = "day"
    daily.to_csv(OUT / "daily_pnl.csv")

    active = daily[(daily.btc_all != 0) | (daily.eth != 0)]
    both_active = daily[(daily.btc_all != 0) & (daily.eth != 0)]

    weekly = daily.resample("W-MON").sum()
    monthly = daily.resample("MS").sum()

    summary = {
        "period": {
            "start": str(pd.Timestamp(start, unit="ms", tz="UTC")),
            "end": str(pd.Timestamp(end, unit="ms", tz="UTC")),
            "days": int(len(days)),
        },
        "trades": {
            "btc_S1_rsi15": int(len(btc_s1)),
            "btc_F1t3": int(len(btc_f1)),
            "btc_all": int(len(btc_all)),
            "eth_V5": int(len(eth)),
        },
        "pnl_sum": {
            "btc_S1_rsi15": round(float(btc_s1.pnl_pct.sum()), 2),
            "btc_F1t3": round(float(btc_f1.pnl_pct.sum()), 2),
            "btc_all": round(float(btc_all.pnl_pct.sum()), 2),
            "eth_V5": round(float(eth.pnl_pct.sum()), 2),
        },
        "daily_corr": {
            "all_days": corr_stats(daily.btc_all, daily.eth),
            "active_days_either": corr_stats(active.btc_all, active.eth),
            "active_days_both": corr_stats(both_active.btc_all, both_active.eth),
            "btc_s1_vs_eth": corr_stats(daily.btc_s1, daily.eth),
            "btc_f1_vs_eth": corr_stats(daily.btc_f1, daily.eth),
            "btc_s1_vs_btc_f1": corr_stats(daily.btc_s1, daily.btc_f1),
        },
        "weekly_corr": corr_stats(weekly.btc_all, weekly.eth),
        "monthly_corr": corr_stats(monthly.btc_all, monthly.eth),
        "monthly_pnl": {
            "btc_all": {str(k.date()): round(float(v), 2) for k, v in monthly.btc_all.items()},
            "eth": {str(k.date()): round(float(v), 2) for k, v in monthly.eth.items()},
        },
        "entry_overlap": {},
    }

    period = (int(start), int(end))
    eth_e = np.sort(eth.entry_ts.to_numpy(np.int64))
    summary["entry_overlap"]["vs_btc_all"] = nearest_overlap(eth_e, np.sort(btc_all.entry_ts.to_numpy(np.int64)), period)
    summary["entry_overlap"]["vs_btc_S1_short"] = nearest_overlap(eth_e, np.sort(btc_s1.entry_ts.to_numpy(np.int64)), period)
    summary["entry_overlap"]["vs_btc_F1_long"] = nearest_overlap(eth_e, np.sort(btc_f1.entry_ts.to_numpy(np.int64)), period)

    # position overlap on a 1-minute grid
    grid = np.arange(start, end, MIN_MS, dtype=np.int64)
    pos = {
        "btc_s1": make_position_grid(btc_s1.entry_ts.to_numpy(), btc_s1.exit_ts.to_numpy(), grid),
        "btc_f1": make_position_grid(btc_f1.entry_ts.to_numpy(), btc_f1.exit_ts.to_numpy(), grid),
        "eth": make_position_grid(eth.entry_ts.to_numpy(), eth.exit_ts.to_numpy(), grid),
    }
    pos["btc_all"] = pos["btc_s1"] | pos["btc_f1"]
    rows = []
    for a, b in (("btc_all", "eth"), ("btc_s1", "eth"), ("btc_f1", "eth")):
        pa, pb = pos[a], pos[b]
        both = int((pa & pb).sum())
        rows.append({
            "pair": f"{a} vs {b}",
            "minutes": int(len(grid)),
            "share_a": round(float(pa.mean()) * 100, 2),
            "share_b": round(float(pb.mean()) * 100, 2),
            "share_both": round(float((pa & pb).mean()) * 100, 2),
            "p_b_given_a": round(float((pa & pb).sum() / max(pa.sum(), 1)) * 100, 2),
            "p_a_given_b": round(float((pa & pb).sum() / max(pb.sum(), 1)) * 100, 2),
            "phi": round(float(np.corrcoef(pa, pb)[0, 1]), 4),
        })
    pd.DataFrame(rows).to_csv(OUT / "position_overlap.csv", index=False)
    summary["position_overlap"] = rows

    # matched-pair PnL correlation (ETH trade -> nearest BTC S1 trade within 1h)
    pairs = []
    s1 = btc_s1.sort_values("entry_ts")
    s1_ts = s1.entry_ts.to_numpy(np.int64)
    for r in eth.itertuples():
        i = np.searchsorted(s1_ts, r.entry_ts)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(s1_ts):
                d = abs(int(s1_ts[j]) - int(r.entry_ts))
                if d <= 24 * 60 * MIN_MS and (best is None or d < best[0]):
                    best = (d, j)
        if best:
            pairs.append({"delta_min": best[0] / MIN_MS,
                          "eth_pnl": r.pnl_pct,
                          "btc_pnl": float(s1.iloc[best[1]].pnl_pct)})
    summary["matched_pairs"] = {}
    pf = pd.DataFrame(pairs) if pairs else pd.DataFrame()
    for name, w in (("1h", 60 * MIN_MS), ("4h", 240 * MIN_MS), ("24h", 1440 * MIN_MS)):
        part = pf[pf.delta_min <= w / MIN_MS] if len(pf) else pf
        if len(part) >= 3:
            summary["matched_pairs"][name] = {
                "n": int(len(part)),
                "delta_median_min": round(float(part.delta_min.median()), 1),
                "pnl_corr": round(float(part.eth_pnl.corr(part.btc_pnl)), 4),
                "pnl_corr_spearman": round(float(part.eth_pnl.corr(part.btc_pnl, method="spearman")), 4),
                "same_sign_share": round(float((np.sign(part.eth_pnl) == np.sign(part.btc_pnl)).mean()) * 100, 1),
            }
        else:
            summary["matched_pairs"][name] = {"n": int(len(part))}

    # per-year breakdown
    btc_years = btc_all.assign(year=btc_all.entry_dt.dt.year)
    eth_years = eth.assign(year=eth.entry_dt.dt.year)
    summary["by_year"] = {}
    for year in sorted(set(btc_years.year) | set(eth_years.year)):
        by = btc_years[btc_years.year == year]
        ey = eth_years[eth_years.year == year]
        if len(by) == 0 or len(ey) == 0:
            continue
        lo = max(by.entry_ts.min(), ey.entry_ts.min())
        hi = min(by.exit_ts.max(), ey.exit_ts.max())
        days_y = pd.date_range(pd.Timestamp(lo, unit="ms", tz="UTC").floor("D"),
                               pd.Timestamp(hi, unit="ms", tz="UTC").floor("D"), freq="D")
        db = by.groupby("day").pnl_pct.sum().reindex(days_y, fill_value=0.0)
        de = ey.groupby("day").pnl_pct.sum().reindex(days_y, fill_value=0.0)
        summary["by_year"][str(year)] = {
            "trades_btc": int(len(by)),
            "trades_eth": int(len(ey)),
            "pnl_btc": round(float(by.pnl_pct.sum()), 2),
            "pnl_eth": round(float(ey.pnl_pct.sum()), 2),
            "daily_corr_active": corr_stats(db[(db != 0) | (de != 0)],
                                            de[(db != 0) | (de != 0)]),
            "overlap_share_eth_entries": overlap_share(
                np.sort(ey.entry_ts.to_numpy(np.int64)),
                np.sort(by.entry_ts.to_numpy(np.int64))),
        }

    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float))

    # compact overlap table for the README
    ov = []
    for scope, d in summary["entry_overlap"].items():
        for w, s in d.items():
            ov.append({"scope": scope, "window": w, **s})
    pd.DataFrame(ov).to_csv(OUT / "overlap.csv", index=False)

    print(json.dumps({k: summary[k] for k in
                      ("period", "trades", "pnl_sum", "daily_corr", "weekly_corr",
                       "monthly_corr", "position_overlap", "matched_pairs", "by_year")},
                     ensure_ascii=False, indent=2, default=float))
    print("\nentry overlap (ETH entries vs BTC entries):")
    print(pd.DataFrame(ov).to_string(index=False))


if __name__ == "__main__":
    main()
