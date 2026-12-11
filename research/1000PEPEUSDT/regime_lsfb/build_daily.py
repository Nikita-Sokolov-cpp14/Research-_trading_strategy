#!/usr/bin/env python3
"""Build daily OHLCV bars for 1000PEPEUSDT from the 2-year 1s file.

Source (external):
    /media/sokolovna/D/crypto_data/research_trading_strategy//media/sokolovna/D/crypto_data/research_trading_strategy/data/1000PEPEUSDT/aggregate_1s.csv
Output:
    research/1000PEPEUSDT/regime_lsfb/daily_ohlc.csv

Usage:
    PYTHONPATH=. python3 research/1000PEPEUSDT/regime_lsfb/build_daily.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/1000PEPEUSDT/aggregate_1s.csv")
OUT = Path("research/1000PEPEUSDT/regime_lsfb/daily_ohlc.csv")
CHUNK = 5_000_000
COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]


def aggregate_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    day = (chunk["ts"] // 86_400_000).astype("int64")
    vol = (chunk["buy_vol"] + chunk["sell_vol"]).astype("float64")
    pv = chunk["vwap"].astype("float64") * vol
    x = pd.DataFrame({
        "day": day,
        "open": chunk["open"].astype("float64"),
        "high": chunk["high"].astype("float64"),
        "low": chunk["low"].astype("float64"),
        "close": chunk["close"].astype("float64"),
        "buy_vol": chunk["buy_vol"].astype("float64"),
        "sell_vol": chunk["sell_vol"].astype("float64"),
        "trade_count": chunk["trade_count"].astype("float64"),
        "vol": vol,
        "pv": pv,
    })
    return x.groupby("day", sort=False).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        trade_count=("trade_count", "sum"),
        vol=("vol", "sum"),
        pv=("pv", "sum"),
    )


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    total = 0
    reader = pd.read_csv(
        SRC, sep="\t", usecols=COLS, dtype={"ts": "int64"},
        chunksize=CHUNK, on_bad_lines="skip",
    )
    for i, chunk in enumerate(reader, start=1):
        total += len(chunk)
        parts.append(aggregate_chunk(chunk))
        print(f"chunk {i}: rows={len(chunk):,} total={total:,}", flush=True)

    g = pd.concat(parts)
    g = g.groupby(level=0, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        trade_count=("trade_count", "sum"),
        vol=("vol", "sum"),
        pv=("pv", "sum"),
    )
    g["date"] = pd.to_datetime(g.index * 86_400_000, unit="ms", utc=True).normalize()
    g["vwap"] = np.divide(g["pv"], g["vol"], out=np.zeros(len(g)), where=g["vol"] > 0)
    g = g.reset_index().rename(columns={"day": "day_ms"})
    g = g[["date", "day_ms", "open", "high", "low", "close", "buy_vol", "sell_vol",
           "trade_count", "vol", "vwap"]].sort_values("date").reset_index(drop=True)
    g.to_csv(OUT, index=False)

    full = pd.date_range(g.date.min(), g.date.max(), freq="D", tz="UTC")
    missing = full.difference(pd.DatetimeIndex(g.date))
    print(f"\nrows={len(g):,}  {g.date.min()} .. {g.date.max()}")
    print(f"missing calendar days: {len(missing)}")
    if len(missing):
        print(missing[:10].tolist())
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
