#!/usr/bin/env python3
"""Проверки отсутствия lookahead и базовой механики бэктеста.

Запуск: python3 levels/sanity_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from levels.backtest import ExitConfig, backtest_events, compute_independent_exits  # noqa: E402
from levels.level_model import LevelConfig, detect_levels, load_bars  # noqa: E402

BARS_PATH = Path(__file__).resolve().parent / "cache" / "BTCUSDT_15m.csv"
OUT_PATH = Path(__file__).resolve().parent / "results" / "sanity_checks.txt"


def check_causal_events() -> str:
    bars = load_bars(BARS_PATH).iloc[:5000].reset_index(drop=True)
    cut = 4200
    cfg = LevelConfig(width_pct=0.004, pivot_len=4)
    ev_full, _, _ = detect_levels(bars, cfg)
    ev_prefix, _, _ = detect_levels(bars.iloc[:cut].reset_index(drop=True), cfg)
    a = ev_full[ev_full["bar_idx"] < cut].reset_index(drop=True)
    b = ev_prefix.reset_index(drop=True)
    assert len(a) == len(b), f"Разное число событий: {len(a)} vs {len(b)}"
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and not pd.api.types.is_bool_dtype(a[c]):
            assert np.allclose(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True), f"Колонка {c} не совпала"
        else:
            assert (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all(), f"Колонка {c} не совпала"
    return f"OK: causality/truncation invariance ({len(a)} событий на первых {cut} барах)"


def _synthetic_bars() -> pd.DataFrame:
    ts0 = 1_700_000_000_000
    step = 15 * 60 * 1000
    rows = [
        # entry bar (close=101)
        (100.0, 101.5, 99.5, 101.0),
        # bar 1: only SL for signal A? neutral
        (101.0, 102.0, 100.0, 101.5),
        # bar 2: TP for A (high 104)
        (101.5, 104.0, 101.0, 103.5),
        (103.5, 104.0, 103.0, 103.8),
    ]
    ts = [ts0 + i * step for i in range(len(rows))]
    return pd.DataFrame(
        {
            "ts": ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
        }
    )


def check_backtest_mechanics() -> str:
    bars = _synthetic_bars()
    ev = pd.DataFrame(
        {
            "bar_idx": [0],
            "signal_ts": [bars.ts.iloc[0]],
            "entry_ts": [bars.ts.iloc[0] + 15 * 60 * 1000],
            "side": [1],
            "entry_price": [101.0],
            "level_lower": [99.0],
            "level_upper": [100.5],
        }
    )
    cfg = ExitConfig(buffer_pct=0.01, tp_mode="rr", tp_value=1.0, max_hold_bars=4, fee_bps=16.0)
    indep = compute_independent_exits(bars, ev, cfg)
    expected_sl = 99.0 * 0.99
    expected_tp = 101.0 + (101.0 - expected_sl)
    assert abs(indep["sl_price"][0] - expected_sl) < 1e-9
    assert abs(indep["tp_price"][0] - expected_tp) < 1e-9
    assert indep["reason"][0] == "tp"

    # Одновременное касание TP и SL в одном баре: при conservative побеждает SL.
    bars2 = bars.copy()
    bars2.loc[1, "high"] = 110.0
    bars2.loc[1, "low"] = 90.0
    indep2 = compute_independent_exits(bars2, ev, cfg)
    assert indep2["reason"][0] == "sl"
    cfg_nc = ExitConfig(0.01, "rr", 1.0, 4, 16.0, conservative_intrabar=False)
    indep3 = compute_independent_exits(bars2, ev, cfg_nc)
    assert indep3["reason"][0] == "tp"

    # Клиппинг периода: сделка не может выйти за end_ts.
    ev_long = ev.copy()
    tr_full, _ = backtest_events(bars, ev_long, cfg)
    assert tr_full.iloc[0]["exit_reason"] == "tp"
    cutoff = int(bars.ts.iloc[1] + 15 * 60 * 1000)  # конец бара 1, до TP-бара
    tr_clip, m_clip = backtest_events(bars, ev_long, cfg, start_ts=bars.ts.iloc[0], end_ts=cutoff)
    assert m_clip["num_trades"] == 1
    assert tr_clip.iloc[0]["exit_reason"] == "timeout"
    assert int(tr_clip.iloc[0]["exit_ts"]) == cutoff
    return "OK: backtest mechanics (SL за уровнем, conservative tie, клиппинг периода)"


def main() -> int:
    lines = [check_causal_events(), check_backtest_mechanics()]
    text = "\n".join(lines) + "\n"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
