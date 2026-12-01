#!/usr/bin/env python3
"""Download historical Open Interest from Bybit V5 public market API.

Example:
    python3 data/download_open_interest.py BTCUSDT --interval 4h \
        --start 01.06.2024 --end 26.11.2026

Output (default):
    data/<SYMBOL>/open_interest_<interval>.csv

Columns:
    timestamp, datetime, open_interest, single_open_interest
For BTCUSDT linear:
    open_interest        = sum of both sides, in BTC
    single_open_interest = one side, in BTC
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib import error, parse, request

API = "https://api.bybit.com/v5/market/open-interest"
USER_AGENT = "HFT-bybit-oi-loader/1.0"
RETRIES = 4
TIMEOUT = 30
LIMIT = 200


def parse_date(value: str) -> date:
    try:
        d = datetime.strptime(value, "%d.%m.%Y").date()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"date must be DD.MM.YYYY: {value}") from exc
    return d


def fetch_page(symbol: str, interval: str, start_ms: int, end_ms: int) -> list[dict]:
    params = parse.urlencode({
        "category": "linear",
        "symbol": symbol,
        "intervalTime": interval,
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": LIMIT,
    })
    url = f"{API}?{params}"
    last_exc = None
    for attempt in range(1, RETRIES + 1):
        try:
            req = request.Request(url, headers={"User-Agent": USER_AGENT})
            with request.urlopen(req, timeout=TIMEOUT) as resp:
                payload = json.load(resp)
            if payload.get("retCode") != 0:
                raise RuntimeError(f"Bybit retCode={payload.get('retCode')} {payload.get('retMsg')}")
            return payload.get("result", {}).get("list", [])
        except (error.URLError, TimeoutError, OSError, json.JSONDecodeError, RuntimeError) as exc:
            last_exc = exc
            if attempt < RETRIES:
                wait = 2 ** (attempt - 1)
                print(f"  retry {attempt}/{RETRIES} in {wait}s: {exc}", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"failed to fetch {url}: {last_exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Bybit historical Open Interest")
    parser.add_argument("symbol", nargs="?", default="BTCUSDT")
    parser.add_argument("--interval", default="4h", choices=["5min", "15min", "30min", "1h", "4h", "1d"])
    parser.add_argument("--start", type=parse_date, default=parse_date("01.06.2024"))
    parser.add_argument("--end", type=parse_date, default=parse_date("26.11.2026"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--sleep", type=float, default=0.25)
    args = parser.parse_args()

    symbol = args.symbol.upper()
    start_ms = int(datetime.combine(args.start, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.combine(args.end, datetime.max.time(), tzinfo=timezone.utc).timestamp() * 1000)
    out = Path(args.output) if args.output else Path("data") / symbol / f"open_interest_{args.interval}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: dict[int, dict] = {}
    cursor_end = end_ms
    page = 0
    print(f"symbol={symbol} interval={args.interval} "
          f"{args.start.isoformat()} .. {args.end.isoformat()} -> {out}", flush=True)
    while cursor_end >= start_ms:
        page += 1
        batch = fetch_page(symbol, args.interval, start_ms, cursor_end)
        if not batch:
            break
        stamps = []
        for item in batch:
            ts = int(item["timestamp"])
            if ts < start_ms or ts > end_ms:
                continue
            stamps.append(ts)
            rows[ts] = {
                "timestamp": ts,
                "datetime": datetime.fromtimestamp(ts / 1000, tz=timezone.utc).isoformat(),
                "open_interest": item.get("openInterest"),
                "single_open_interest": item.get("singleOpenInterest"),
            }
        if not stamps:
            break
        oldest = min(stamps)
        print(f"  page {page}: {len(batch)} rows, oldest={datetime.fromtimestamp(oldest/1000, tz=timezone.utc)}",
              flush=True)
        if oldest <= start_ms:
            break
        cursor_end = oldest - 1
        time.sleep(max(args.sleep, 0.0))

    if not rows:
        raise SystemExit("No OI rows returned.")

    data = sorted(rows.values(), key=lambda r: r["timestamp"])
    with out.open("w", encoding="utf-8", newline="") as f:
        f.write("timestamp,datetime,open_interest,single_open_interest\n")
        for r in data:
            f.write(f'{r["timestamp"]},{r["datetime"]},{r["open_interest"]},{r["single_open_interest"]}\n')

    print(f"\nrows={len(data)}  {data[0]['datetime']} .. {data[-1]['datetime']}")
    print(f"wrote {out} ({out.stat().st_size/1e3:.1f} KB)")
    print("unit: BTCUSDT linear open_interest is in BTC (not USD)")


if __name__ == "__main__":
    main()
