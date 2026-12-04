#!/usr/bin/env python3
"""Extract every `long` regime window (plus warm-up) into its own 1s file.

Also writes an exact copy of the first long regime (no warm-up) for the
walk-forward run, matching how the short study built its target window.

Outputs (large 1s files, kept outside the repo):
    /tmp/opencode/long_windows/long_YYYYMMDD_YYYYMMDD.csv
    /tmp/opencode/long_windows/target_exact.csv

Usage:
    PYTHONPATH=. python3 research/BTCUSDT/long/extract_long_windows.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SRC = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv")
REGIME = ROOT / "research/BTCUSDT/out/regime_lsfb/regime_periods_ema_20_100_c3.csv"
OUT = Path("/tmp/opencode/long_windows")
WARMUP_DAYS = 4
COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]
DAY_MS = 86_400_000


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(REGIME, parse_dates=["start", "end"])
    periods = periods[periods.regime == "long"].sort_values("start").reset_index(drop=True)

    specs = []
    for idx, row in enumerate(periods.itertuples()):
        start_day = pd.Timestamp(row.start).normalize()
        end_day = pd.Timestamp(row.end).normalize()
        start_ms = int(start_day.value // 1_000_000)
        end_ms = int((end_day + pd.Timedelta(days=1)).value // 1_000_000) - 1
        label = f"long_{start_day:%Y%m%d}_{end_day:%Y%m%d}"
        specs.append({
            "file": OUT / f"{label}.csv",
            "start": start_ms, "end": end_ms,
            "warm": start_ms - WARMUP_DAYS * DAY_MS,
            "label": label,
        })
        print(f"planned {label}: {start_day.date()} .. {end_day.date()}")
        if idx == 0:
            specs.append({
                "file": OUT / "target_exact.csv",
                "start": start_ms, "end": end_ms, "warm": start_ms,
                "label": "target_exact",
            })
            print(f"planned target_exact: {start_day.date()} .. {end_day.date()}")

    handles = {}
    try:
        for spec in specs:
            fh = spec["file"].open("w", encoding="utf-8")
            fh.write("\t".join(COLS) + "\n")
            handles[spec["label"]] = fh
        total = 0
        reader = pd.read_csv(SRC, sep="\t", usecols=COLS, dtype={"ts": "int64"},
                             chunksize=5_000_000, on_bad_lines="skip")
        for chunk in reader:
            total += len(chunk)
            for spec in specs:
                if chunk.ts.iloc[-1] < spec["warm"] or chunk.ts.iloc[0] > spec["end"]:
                    continue
                part = chunk[(chunk.ts >= spec["warm"]) & (chunk.ts <= spec["end"])]
                if len(part):
                    part.to_csv(handles[spec["label"]], sep="\t", index=False, header=False)
            print(f"scanned {total:,}", flush=True)
    finally:
        for fh in handles.values():
            fh.close()

    for spec in specs:
        n = sum(1 for _ in spec["file"].open()) - 1
        print(f"{spec['label']}: rows={n:,} "
              f"size={spec['file'].stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
