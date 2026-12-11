#!/usr/bin/env python3
"""Extract an exact date range from the 2-year 1s file (no warm-up).

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/long/extract_target.py 2025-04-29 2025-05-31
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SRC = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/1000PEPEUSDT/aggregate_1s.csv")
OUT = Path("/tmp/opencode/pepe_windows")
COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]


def main() -> None:
    start, end = sys.argv[1], sys.argv[2]
    start_ts = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    end_ts = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
    out = OUT / f"target_{start.replace('-', '')}_{end.replace('-', '')}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    first = True
    reader = pd.read_csv(SRC, sep="\t", usecols=COLS, dtype={"ts": "int64"},
                         chunksize=5_000_000, on_bad_lines="skip")
    for chunk in reader:
        part = chunk[(chunk.ts >= start_ts) & (chunk.ts <= end_ts)]
        if part.empty:
            continue
        part.to_csv(out, sep="\t", index=False, mode="w" if first else "a", header=first)
        first = False
        total += len(part)
        print(f"rows={total:,}", flush=True)
    print(f"wrote {out} rows={total:,} ({start} .. {end})")


if __name__ == "__main__":
    main()
