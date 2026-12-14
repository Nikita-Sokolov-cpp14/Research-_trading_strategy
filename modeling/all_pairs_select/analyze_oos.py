#!/usr/bin/env python3
"""Walk-forward stability check: select N/T on 2025, test on 2026.

The grid metrics (build_grid.py) contain per-year nets.  For every pair we run
the same robust selection on 2025 only, then evaluate the selected combo on
2026.  This shows whether the per-pair tuning generalises or is in-sample luck.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/all_pairs"))
sys.path.insert(0, str(ROOT / "modeling/all_pairs_select"))
import analyze_all as aa  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID_N = list(range(1, 16))
GRID_T = list(range(2, 11))
MIN_GAIN = 1.0


def market_pair_year(sym: str, year: int) -> float:
    t = pd.read_csv(HERE / "trades_market" / f"{sym}.csv")
    t["wpnl"] = t["weight"] * t["pnl_pct"]
    t["year"] = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.year
    return float(t[t.year == year].wpnl.sum())


def select_train(g: pd.DataFrame, train_col: str, market_train: float):
    idx = g.set_index(["N", "T"])
    pivot = idx[train_col].unstack("T")
    best = None
    for N in GRID_N:
        for T in GRID_T:
            center = float(pivot.loc[N, T])
            n0, n1 = max(GRID_N[0], N - 1), min(GRID_N[-1], N + 1)
            t0, t1 = max(GRID_T[0], T - 1), min(GRID_T[-1], T + 1)
            smoothed = float(np.nanmedian(pivot.loc[n0:n1, t0:t1].to_numpy()))
            if center >= market_train + MIN_GAIN and smoothed >= market_train + MIN_GAIN * 0.5:
                score = (smoothed, center, -N, -T)
                if best is None or score > best["score"]:
                    best = dict(N=N, T=T, center=center, smoothed=smoothed, score=score)
    return best


def main() -> None:
    grid = pd.read_csv(HERE / "grid_metrics.csv")
    all_pairs = sorted(grid.symbol.unique())
    rows = []
    for sym in all_pairs:
        g = grid[grid.symbol == sym]
        m25 = market_pair_year(sym, 2025)
        m26 = market_pair_year(sym, 2026)
        # train on 2025
        best = select_train(g, "net_2025", m25)
        if best is None:
            mode, N, T = "market", 0, 0
            test = m26
            train = m25
        else:
            mode, N, T = "limit", best["N"], best["T"]
            row = g[(g["N"] == N) & (g["T"] == T)].iloc[0]
            test = float(row["net_2026"])
            train = float(row["net_2025"])
        # train on 2024+2025
        g2 = g.copy()
        g2["net_2425"] = g2["net_2024"].fillna(0) + g2["net_2025"].fillna(0)
        m2425 = market_pair_year(sym, 2024) + m25
        best2 = select_train(g2, "net_2425", m2425)
        if best2 is None:
            mode2, N2, T2, test2 = "market", 0, 0, m26
        else:
            mode2, N2, T2 = "limit", best2["N"], best2["T"]
            row2 = g2[(g2["N"] == N2) & (g2["T"] == T2)].iloc[0]
            test2 = float(row2["net_2026"])
        rows.append(dict(symbol=sym, market_2025=round(m25, 2), market_2026=round(m26, 2),
                         mode=mode, N=N, T=T, train_2025=round(train, 2),
                         test_2026=round(test, 2), delta_2026=round(test - m26, 2),
                         mode_2425=mode2, N_2425=N2, T_2425=T2,
                         test_2026_2425=round(test2, 2), delta_2026_2425=round(test2 - m26, 2)))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "oos_selected.csv", index=False)

    # portfolio 2026 nets (unclipped, to match the grid's net_2026)
    import analyze_select as a

    def load_dir_unclipped(path):
        frames = [pd.read_csv(f) for f in sorted(Path(path).glob("*.csv"))]
        t = pd.concat(frames, ignore_index=True)
        t["wpnl"] = t["weight"] * t["pnl_pct"]
        return t

    def build_common_unclipped():
        frames = []
        for sym in sorted(p.stem for p in (HERE / "trades_market").glob("*.csv")):
            use_n2 = a.median_price(sym) < 1.0 or sym == "ZROUSDT"
            src = a.ALL / ("trades_limit_n2" if use_n2 else "trades_limit") / f"{sym}.csv"
            frames.append(pd.read_csv(src))
        t = pd.concat(frames, ignore_index=True)
        t["wpnl"] = t["weight"] * t["pnl_pct"]
        return t

    common = build_common_unclipped()
    ind = load_dir_unclipped(HERE / "trades_selected")
    market = load_dir_unclipped(HERE / "trades_market")

    def net_year(t, year):
        t = t.copy()
        t["year"] = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.year
        return float(t[t.year == year].wpnl.sum())

    summary = {
        "train_2025": {
            "oos_2026_net": round(float(d.test_2026.sum()), 2),
            "market_2026_net": round(net_year(market, 2026), 2),
            "common_2026_net": round(net_year(common, 2026), 2),
            "insample_individual_2026_net": round(net_year(ind, 2026), 2),
        },
        "train_2024_2025": {
            "oos_2026_net": round(float(d.test_2026_2425.sum()), 2),
            "market_2026_net": round(net_year(market, 2026), 2),
            "common_2026_net": round(net_year(common, 2026), 2),
            "insample_individual_2026_net": round(net_year(ind, 2026), 2),
        },
    }
    (HERE / "oos_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(d.to_string(index=False))
    print("\n", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
