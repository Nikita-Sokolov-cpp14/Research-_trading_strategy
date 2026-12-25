#!/usr/bin/env python3
"""Проверки реплики UT Bot: причинность сигналов и базовая механика сделок."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trading_view.utbot import compute_utbot, simulate_utbot  # noqa: E402

BARS = Path(__file__).resolve().parent / "cache" / "BTCUSDT_15m.csv"
OUT = Path(__file__).resolve().parent / "results" / "sanity_checks.txt"


def main() -> int:
    bars = pd.read_csv(BARS)
    bars["datetime"] = pd.to_datetime(bars["datetime"], utc=True)
    cut = 4000
    prefix = bars.iloc[:5000].reset_index(drop=True)
    short = bars.iloc[:cut].reset_index(drop=True)
    for ha in (False, True):
        full = compute_utbot(prefix, 1.0, 10, ha)
        pre = compute_utbot(short, 1.0, 10, ha)
        for key in ("stop", "buy", "sell", "src"):
            a = full[key][:cut]
            b = pre[key]
            if key == "stop":
                assert np.allclose(a, b, equal_nan=True), f"{key} ha={ha} не совпал"
            else:
                assert np.array_equal(a, b), f"{key} ha={ha} не совпал"
    # Сигналы должны чередоваться buy/sell.
    sig = compute_utbot(prefix, 1.0, 10, False)
    seq = []
    for i in range(len(prefix)):
        if sig["buy"][i]:
            seq.append(1)
        if sig["sell"][i]:
            seq.append(-1)
    assert all(seq[i] != seq[i + 1] for i in range(len(seq) - 1)), "buy/sell не чередуются"
    # Базовая механика: 2 флипа, комиссия 16 bps.
    res = simulate_utbot(prefix, sig, fee_bps=16.0, direction="both", bar_ms=15 * 60_000)
    assert res.metrics["num_trades"] == len(seq) - 1 or res.metrics["num_trades"] == len(seq)
    line = (
        f"OK: causality/truncation invariance (ha=False/True, cut={cut}); "
        f"alternation OK; flips={len(seq)}; trades={res.metrics['num_trades']}"
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
