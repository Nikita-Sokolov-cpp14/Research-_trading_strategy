#!/usr/bin/env python3
"""Split the BTCUSDT and ETHUSDT 1s files into monthly parquet slices.

Needed for the cross-asset correlation study: the full 1s files do not fit
into RAM, and the PFD pipeline needs 5-day warm-up plus 3-day tail per slice.

Usage:
    PYTHONPATH=. python3 research/correlation/build_slices.py btc
    PYTHONPATH=. python3 research/correlation/build_slices.py eth
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path("/tmp/opencode/corr")
COLS = ["ts", "high", "low", "close", "buy_vol", "sell_vol", "vwap"]
DAY_MS = 86_400_000

SOURCES = {
    "btc": Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv"),
    "eth": Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/ETHUSDT/aggregate_1s.csv"),
}


def month_keys(ts: np.ndarray) -> np.ndarray:
    days = ts // DAY_MS
    lo, hi = int(days.min()), int(days.max())
    table_days = np.arange(lo, hi + 1, dtype=np.int64)
    stamps = pd.to_datetime(table_days * DAY_MS, unit="ms", utc=True)
    keys = stamps.strftime("%Y-%m").to_numpy()
    return keys[days - lo]


def main() -> None:
    symbol = sys.argv[1]
    src = SOURCES[symbol]
    out_dir = OUT / symbol
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    reader = pd.read_csv(src, sep="\t", usecols=COLS, dtype={"ts": "int64"},
                         chunksize=4_000_000, on_bad_lines="skip")
    for i, chunk in enumerate(reader, start=1):
        keys = month_keys(chunk.ts.to_numpy(np.int64))
        for key in np.unique(keys):
            part = chunk.loc[keys == key]
            # a month can straddle two 4M-row chunks, so write parts first and
            # merge them afterwards (never overwrite an existing month file)
            part.to_parquet(out_dir / f"{key}.part{i:02d}.parquet",
                            index=False, compression="zstd")
        total += len(chunk)
        print(f"{symbol} chunk {i}: rows={len(chunk):,} total={total:,}", flush=True)

    for month in sorted({p.name.split(".")[0] for p in out_dir.glob("*.part*.parquet")}):
        parts = [pd.read_parquet(p) for p in sorted(out_dir.glob(f"{month}.part*.parquet"))]
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["ts"], keep="last")
        merged = merged.sort_values("ts").reset_index(drop=True)
        merged.to_parquet(out_dir / f"{month}.parquet", index=False, compression="zstd")
        for p in out_dir.glob(f"{month}.part*.parquet"):
            p.unlink()
        print(f"{symbol} {month}: {len(merged):,} rows", flush=True)
    print(f"done {symbol}: {total:,} rows -> {out_dir}")


if __name__ == "__main__":
    main()
