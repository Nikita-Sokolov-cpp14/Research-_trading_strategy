#!/usr/bin/env python3
"""Потоковая агрегация 1s-данных Bybit в 15m-бары для исследования уровней.

Читает большой TSV/CSV чанками, не загружая его целиком в память, и кэширует
результат в ``levels/cache/<SYMBOL>_15m.csv``.

Запуск:
    python3 levels/build_bars.py --symbol BTCUSDT
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SOURCE = Path(
    "/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv"
)
CACHE_DIR = Path(__file__).resolve().parent / "cache"
COLS = ["ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"]


def _detect_sep(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    if "\t" in first:
        return "\t"
    if ";" in first and "," not in first:
        return ";"
    return ","


def _aggregate_chunk(chunk: pd.DataFrame, step_ms: int) -> pd.DataFrame:
    x = pd.DataFrame(
        {
            "ts": (chunk["ts"].to_numpy(dtype=np.int64) // step_ms) * step_ms,
            "open": pd.to_numeric(chunk["open"], errors="coerce").to_numpy(dtype=np.float64),
            "high": pd.to_numeric(chunk["high"], errors="coerce").to_numpy(dtype=np.float64),
            "low": pd.to_numeric(chunk["low"], errors="coerce").to_numpy(dtype=np.float64),
            "close": pd.to_numeric(chunk["close"], errors="coerce").to_numpy(dtype=np.float64),
            "buy_vol": pd.to_numeric(chunk["buy_vol"], errors="coerce").to_numpy(dtype=np.float64),
            "sell_vol": pd.to_numeric(chunk["sell_vol"], errors="coerce").to_numpy(dtype=np.float64),
            "trade_count": pd.to_numeric(chunk["trade_count"], errors="coerce").to_numpy(dtype=np.float64),
            "vwap": pd.to_numeric(chunk["vwap"], errors="coerce").to_numpy(dtype=np.float64),
        }
    )
    x["vol"] = x["buy_vol"].fillna(0.0) + x["sell_vol"].fillna(0.0)
    x["pv"] = x["vwap"].fillna(x["close"]) * x["vol"]
    x["notional"] = x["close"] * x["vol"]
    grouped = x.groupby("ts", sort=False).agg(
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
    return grouped


def build_bars(
    source: Path,
    out_path: Path,
    interval_min: int = 15,
    chunksize: int = 5_000_000,
) -> pd.DataFrame:
    if not source.exists():
        raise FileNotFoundError(source)
    step_ms = int(interval_min) * 60_000
    sep = _detect_sep(source)
    t0 = time.time()
    parts = []
    total_rows = 0
    reader = pd.read_csv(
        source,
        sep=sep,
        usecols=COLS,
        dtype={"ts": "int64"},
        chunksize=int(chunksize),
        on_bad_lines="skip",
    )
    for i, chunk in enumerate(reader, start=1):
        chunk = chunk.dropna(subset=["ts"])
        if chunk.empty:
            continue
        total_rows += len(chunk)
        parts.append(_aggregate_chunk(chunk, step_ms))
        print(f"  chunk {i}: rows={len(chunk):,} total={total_rows:,} ({time.time()-t0:.1f}s)", flush=True)

    if not parts:
        raise ValueError("Нет данных для агрегации")

    # Склеиваем части и ещё раз группируем: границы чанков могли разрезать бар.
    # open/close восстанавливаем по порядку появления чанков.
    for p in parts:
        p["_part"] = np.arange(len(p))
    # Проще и надёжно: после concat сортируем по ts и для каждого bucket берём
    # first open / last close из уже упорядоченных кусков.
    full = pd.concat(parts)
    # Внутри каждого chunk groupby сохраняет порядок первого появления ts;
    # разные chunk не пересекаются по времени, поэтому корректный порядок
    # open/close получается через first/last после сортировки по chunk-порядку.
    # Добавим глобальный номер строки по порядку следования частей.
    full = full.reset_index()
    full["_order"] = np.arange(len(full))
    agg = full.groupby("ts", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        buy_vol=("buy_vol", "sum"),
        sell_vol=("sell_vol", "sum"),
        trade_count=("trade_count", "sum"),
        vol=("vol", "sum"),
        pv=("pv", "sum"),
        _first_order=("_order", "min"),
        _last_order=("_order", "max"),
    )
    # Порядок open/close в agg выше может быть неверным между чанками только
    # если один ts встретился в разных чанках; берём значения по _order.
    full = full.sort_values("_order")
    first_rows = full.drop_duplicates("ts", keep="first").set_index("ts")
    last_rows = full.drop_duplicates("ts", keep="last").set_index("ts")
    agg["open"] = first_rows["open"].reindex(agg.index).to_numpy()
    agg["close"] = last_rows["close"].reindex(agg.index).to_numpy()
    agg = agg.drop(columns=["_first_order", "_last_order"])

    # Если в одном ts реально были строки из разных чанков, high/low/суммы уже
    # верны, а open/close исправлены через first_rows/last_rows.
    out = agg.reset_index()
    out["vwap"] = np.divide(
        out["pv"].to_numpy(dtype=np.float64),
        out["vol"].to_numpy(dtype=np.float64),
        out=np.zeros(len(out), dtype=np.float64),
        where=out["vol"].to_numpy(dtype=np.float64) > 0,
    )
    out["flow"] = np.divide(
        out["buy_vol"].to_numpy(dtype=np.float64) - out["sell_vol"].to_numpy(dtype=np.float64),
        out["vol"].to_numpy(dtype=np.float64),
        out=np.zeros(len(out), dtype=np.float64),
        where=out["vol"].to_numpy(dtype=np.float64) > 0,
    )
    out["datetime"] = pd.to_datetime(out["ts"], unit="ms", utc=True)
    out["close_ts"] = out["ts"] + step_ms
    out = out[
        [
            "ts", "datetime", "open", "high", "low", "close",
            "buy_vol", "sell_vol", "vol", "trade_count", "vwap", "flow", "close_ts",
        ]
    ]
    # Базовая валидация.
    out = out.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    neg_vol = (out["vol"] < 0).any()
    bad = out[["open", "high", "low", "close", "vwap"]].isna().any().any()
    if bad or neg_vol:
        raise ValueError(f"Некорректные бары: bad={bad}, neg_vol={neg_vol}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    diffs = np.diff(out["ts"].to_numpy(dtype=np.int64))
    missing = int(np.sum(diffs > step_ms)) if len(diffs) else 0
    gaps_sec = (diffs[diffs > step_ms] - step_ms) / 1000.0 if len(diffs) else np.array([])
    print(
        f"Готово: {out_path}; строк={len(out):,}; "
        f"{out['datetime'].iloc[0]} .. {out['datetime'].iloc[-1]}; "
        f"пропусков_баров={missing}; макс_разрыв={gaps_sec.max() if len(gaps_sec) else 0:.0f}s; "
        f"время={time.time()-t0:.1f}s",
        flush=True,
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--interval-min", type=int, default=15)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--chunksize", type=int, default=5_000_000)
    args = parser.parse_args()
    out_path = args.out or (CACHE_DIR / f"{args.symbol}_{args.interval_min}m.csv")
    build_bars(args.source, out_path, args.interval_min, args.chunksize)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
