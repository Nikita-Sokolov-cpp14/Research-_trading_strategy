#!/usr/bin/env python3
"""Post-hoc диагностика лучшего кластера (sb_div_opposite, ширина 1%, pivot 12).

Важно: конфигурация найдена просмотром OOS-сетки, а не зафиксирована заранее,
поэтому её результаты — гипотеза для следующих проверок, а не доказанный edge.

Запуск: python3 levels/posthoc_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from levels.backtest import ExitConfig, backtest_events  # noqa: E402
from levels.grid_eval import signal_filter_mask  # noqa: E402
from levels.level_model import load_bars  # noqa: E402

LEVELS_DIR = Path(__file__).resolve().parent
RESULTS = LEVELS_DIR / "results"
BARS_PATH = LEVELS_DIR / "cache" / "BTCUSDT_15m.csv"
EVENTS_PATH = LEVELS_DIR / "cache" / "events" / "ev_w100_p12.parquet"
RNG_SEED = 42


def bootstrap_sum_p(pnl: np.ndarray, n_boot: int = 20000) -> dict[str, float]:
    rng = np.random.default_rng(RNG_SEED)
    pnl = np.asarray(pnl, dtype=np.float64)
    n = len(pnl)
    if n == 0:
        return {"prob_sum_le_0": 1.0, "q05": 0.0, "q95": 0.0}
    sums = rng.choice(pnl, size=(n_boot, n), replace=True).sum(axis=1)
    return {
        "prob_sum_le_0": float(np.mean(sums <= 0.0)),
        "q05": float(np.quantile(sums, 0.05)),
        "q95": float(np.quantile(sums, 0.95)),
    }


def main() -> int:
    bars = load_bars(BARS_PATH)
    ev = pd.read_parquet(EVENTS_PATH)
    sub = ev[signal_filter_mask(ev, "sb_div_opposite")].reset_index(drop=True)
    cfg = ExitConfig(0.004, "rr", 5.0, 384, 16.0)
    trades, metrics = backtest_events(bars, sub, cfg)
    trades.to_csv(RESULTS / "trades_candidate_div_opposite.csv", index=False)

    t = trades.copy()
    t["dt"] = pd.to_datetime(t["entry_ts"], unit="ms", utc=True)
    bins = [
        pd.Timestamp("2024-09-01", tz="UTC"),
        pd.Timestamp("2025-03-01", tz="UTC"),
        pd.Timestamp("2025-09-01", tz="UTC"),
        pd.Timestamp("2026-03-01", tz="UTC"),
        pd.Timestamp("2026-12-22", tz="UTC"),
    ]
    t["block"] = pd.cut(
        t["dt"], bins, right=False,
        labels=["2024-09..2025-02", "2025-03..2025-08", "2025-09..2026-02", "2026-03..2026-12"],
    )
    blocks = (
        t.groupby("block", observed=True)
        .agg(
            trades=("pnl_pct", "size"),
            gross_pnl_pct=("gross_pnl_pct", "sum"),
            net16_pct=("pnl_pct", "sum"),
            win_rate=("pnl_pct", lambda x: float((x > 0).mean())),
        )
        .reset_index()
    )
    blocks.to_csv(RESULTS / "candidate_div_opposite_blocks.csv", index=False)

    # Кластер по сетке: все конфигурации div_opposite с >=30 OOS-сделками.
    gs = pd.read_csv(RESULTS / "grid_summary.csv")
    family = gs[(gs["filter"] == "sb_div_opposite") & (gs["test_num_trades"] >= 30)].copy()
    fam_by_width = (
        family.groupby("width_pct")
        .agg(
            configs=("test_net_pnl_pct", "size"),
            positive_test_net16=("test_net_pnl_pct", lambda x: int((x > 0).sum())),
            positive_full_net16=("full_net_pnl_pct", lambda x: int((x > 0).sum())),
            positive_both=("test_net_pnl_pct", lambda x: 0),  # заполним ниже
            median_test_net16=("test_net_pnl_pct", "median"),
            max_test_net16=("test_net_pnl_pct", "max"),
        )
        .reset_index()
    )
    both_series = []
    for w, g in family.groupby("width_pct"):
        both_series.append(int(((g["full_net_pnl_pct"] > 0) & (g["test_net_pnl_pct"] > 0)).sum()))
    fam_by_width = fam_by_width.sort_values("width_pct").reset_index(drop=True)
    fam_by_width["positive_both"] = both_series
    fam_by_width.to_csv(RESULTS / "div_opposite_by_width.csv", index=False)

    wide = family[
        family["width_pct"].isin([0.008, 0.010])
        & family["pivot_len"].isin([8, 12])
    ].sort_values("test_net_pnl_pct", ascending=False)
    wide.to_csv(RESULTS / "div_opposite_wide_neighborhood.csv", index=False)

    # Bootstrap для кандидата и walk-forward gated.
    wf = pd.read_csv(RESULTS / "trades_walk_forward_gated.csv")
    summary = {
        "candidate": {
            "spec": {
                "width_pct": 0.01, "pivot_len": 12, "filter": "sb_div_opposite",
                "buffer_pct": 0.004, "tp_mode": "rr", "tp_value": 5.0,
                "max_hold_bars": 384,
            },
            "full_metrics_net16": {
                k: metrics[k] for k in (
                    "num_trades", "gross_pnl_pct", "net_pnl_pct", "expectancy_pct",
                    "profit_factor", "win_rate", "max_drawdown_pct",
                )
            },
            "net_pct_without_top3_trades": float(
                trades["pnl_pct"].sum() - trades.nlargest(3, "pnl_pct")["pnl_pct"].sum()
            ),
            "bootstrap_net16": bootstrap_sum_p(trades["pnl_pct"].to_numpy()),
        },
        "walk_forward_gated": {},
        "notes": (
            "Кандидат выбран post-hoc по OOS-таблице; bootstrap и блоки — диагностика "
            "хрупкости, а не подтверждение готовой стратегии."
        ),
    }
    for fee in (0.0, 5.5, 16.0):
        pnl = wf["gross_pnl_pct"].to_numpy() - 2.0 * fee / 100.0
        summary["walk_forward_gated"][f"fee_{fee}"] = {
            "num_trades": int(len(pnl)),
            "net_pnl_pct": float(pnl.sum()),
            "bootstrap": bootstrap_sum_p(pnl),
        }
    (RESULTS / "posthoc_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
