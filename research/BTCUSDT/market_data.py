#!/usr/bin/env python3
"""Shared market-data helpers for classic-indicator research.

Builds/caches 5m OHLCV bars from the 2-year 1s file.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv")
CACHE = Path("research/BTCUSDT/out/indicators/BTCUSDT_5m.csv")
STEP_MS = 5 * 60 * 1000
CHUNK = 5_000_000
COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]


def _aggregate_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    bucket = (chunk["ts"] // STEP_MS) * STEP_MS
    vol = (chunk["buy_vol"] + chunk["sell_vol"]).astype("float64")
    x = pd.DataFrame({
        "ts": bucket,
        "open": chunk["open"].astype("float64"),
        "high": chunk["high"].astype("float64"),
        "low": chunk["low"].astype("float64"),
        "close": chunk["close"].astype("float64"),
        "buy_vol": chunk["buy_vol"].astype("float64"),
        "sell_vol": chunk["sell_vol"].astype("float64"),
        "trade_count": chunk["trade_count"].astype("float64"),
        "vol": vol,
        "pv": chunk["vwap"].astype("float64") * vol,
    })
    return x.groupby("ts", sort=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"), trade_count=("trade_count", "sum"),
        vol=("vol", "sum"), pv=("pv", "sum"),
    )


def build_5m() -> pd.DataFrame:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    parts, total = [], 0
    reader = pd.read_csv(SOURCE, sep="\t", usecols=COLS, dtype={"ts": "int64"},
                         chunksize=CHUNK, on_bad_lines="skip")
    for i, chunk in enumerate(reader, start=1):
        total += len(chunk)
        parts.append(_aggregate_chunk(chunk))
        print(f"5m chunk {i}: rows={len(chunk):,} total={total:,}", flush=True)
    g = pd.concat(parts).groupby(level=0, sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"), trade_count=("trade_count", "sum"),
        vol=("vol", "sum"), pv=("pv", "sum"),
    )
    g["datetime"] = pd.to_datetime(g.index, unit="ms", utc=True)
    g["vwap"] = np.divide(g["pv"], g["vol"], out=np.zeros(len(g)), where=g["vol"] > 0)
    g = g.reset_index()[["ts", "datetime", "open", "high", "low", "close",
                          "buy_vol", "sell_vol", "trade_count", "vol", "vwap"]]
    g.to_csv(CACHE, index=False)
    print(f"wrote {CACHE} rows={len(g):,} {g.datetime.min()} .. {g.datetime.max()}")
    return g


def load_5m() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["datetime"])
    return build_5m()


def resample_bars(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = d.set_index("datetime").sort_index()
    x = x.assign(pv=x["vwap"] * x["vol"])
    g = x.resample(rule).agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
        "buy_vol": "sum", "sell_vol": "sum", "trade_count": "sum",
        "vol": "sum", "pv": "sum",
    }).dropna(subset=["close"])
    g["vwap"] = np.divide(g["pv"], g["vol"], out=np.zeros(len(g)), where=g["vol"] > 0)
    g = g.reset_index()
    g["ts"] = (g["datetime"].dt.as_unit("ns").astype("int64") // 1_000_000).astype("int64")
    return g[["ts", "datetime", "open", "high", "low", "close", "buy_vol", "sell_vol",
              "trade_count", "vol", "vwap"]]
