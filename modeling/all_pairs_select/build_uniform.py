#!/usr/bin/env python3
"""Build trades for uniform policies: N=3/T=5 and N=2/T=5 for all pairs."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_grid as bg  # noqa: E402


def main() -> None:
    out_n3 = HERE / "uniform_N3_T5"
    out_n2 = HERE / "uniform_N2_T5"
    out_n3.mkdir(parents=True, exist_ok=True)
    out_n2.mkdir(parents=True, exist_ok=True)
    for sym in bg.CONFIGS:
        cfgs, tick, arrays, gap_pos, sigs, market = bg.prepare_pair(sym)
        for N, out in ((3, out_n3), (2, out_n2)):
            pair = bg.simulate_pair(sym, cfgs, tick, arrays, gap_pos, sigs, N, 5)
            pair.to_csv(out / f"{sym}.csv", index=False)
            print(f"{sym} N={N} T=5: trades={len(pair)} net={pair.wpnl.sum():+.2f}", flush=True)


if __name__ == "__main__":
    main()
