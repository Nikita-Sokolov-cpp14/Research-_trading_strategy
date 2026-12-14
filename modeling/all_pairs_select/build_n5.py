#!/usr/bin/env python3
"""Build N=5/T=5 trades for the pairs where it improves."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_grid as bg  # noqa: E402

PAIRS = ["BTCUSDT", "BCHUSDT", "DOGEUSDT", "ETHUSDT", "ADAUSDT", "NEARUSDT", "DOTUSDT", "OPUSDT"]


def main() -> None:
    out = HERE / "uniform_N5_T5"
    out.mkdir(parents=True, exist_ok=True)
    for sym in PAIRS:
        cfgs, tick, arrays, gap_pos, sigs, market = bg.prepare_pair(sym)
        pair = bg.simulate_pair(sym, cfgs, tick, arrays, gap_pos, sigs, 5, 5)
        pair.to_csv(out / f"{sym}.csv", index=False)
        print(f"{sym} N=5 T=5: trades={len(pair)} net={pair.wpnl.sum():+.2f}", flush=True)


if __name__ == "__main__":
    main()
