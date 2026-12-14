#!/usr/bin/env python3
"""Re-run the limit model with N=2 for the cheap/high-relative-offset pairs."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_all as b  # noqa: E402

PAIRS = ["1000PEPEUSDT", "DOGEUSDT", "OPUSDT", "ADAUSDT", "MNTUSDT", "JUPUSDT", "NEARUSDT"]
OUT = HERE / "trades_limit_n2"


def main() -> None:
    b.N_TICKS = 2
    OUT.mkdir(parents=True, exist_ok=True)
    for sym in PAIRS:
        _, lim = b.build_pair(sym)
        lim.to_csv(OUT / f"{sym}.csv", index=False)
        print(f"saved {OUT / (sym + '.csv')} ({len(lim)} trades)", flush=True)


if __name__ == "__main__":
    main()
