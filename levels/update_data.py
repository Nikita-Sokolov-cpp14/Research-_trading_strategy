#!/usr/bin/env python3
"""Дозагрузка 1s-агрегатов Bybit в существующий внешний aggregate_1s.csv.

Скрипт не трогает каталог ``data/`` репозитория: скачивание идёт во временный
staging-каталог, затем проверенные новые строки дописываются в конец файла
источника. По умолчанию догружает все недостающие полные UTC-дни до вчерашнего.

Пример:
    python3 levels/update_data.py --symbol BTCUSDT --end 21.12.2026
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

DEFAULT_SOURCE = Path(
    "/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNLOADER = REPO_ROOT / "data" / "download_aggregate_1s.py"
STAGING_ROOT = Path("/tmp/opencode/levels_update")


def _load_downloader():
    spec = importlib.util.spec_from_file_location("pfd_download_aggregate_1s", DOWNLOADER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Не удалось загрузить {DOWNLOADER}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_ddmmyyyy(value: str) -> date:
    return datetime.strptime(value, "%d.%m.%Y").date()


def _last_ts_ms(path: Path) -> int:
    """Последний ts из хвоста TSV без чтения всего файла."""
    with path.open("rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 8192))
        tail = fh.read().decode("utf-8", errors="replace").strip().splitlines()
    for line in reversed(tail):
        if not line or line.startswith("ts\t"):
            continue
        try:
            return int(line.split("\t", 1)[0])
        except ValueError:
            continue
    raise RuntimeError(f"Не найден последний ts в {path}")


def _append_staged(source: Path, staged: Path, expected_last_ts: int) -> int:
    """Проверяет staged-файл и дописывает его строки в source. Возвращает число строк."""
    first_new_ts = None
    new_rows = 0
    last_new_ts = expected_last_ts
    with staged.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if header.strip().split("\t") != [
            "ts", "open", "high", "low", "close", "buy_vol", "sell_vol", "trade_count", "vwap"
        ]:
            raise RuntimeError(f"Неожиданный заголовок staged-файла: {header!r}")
        lines = []
        for line in fh:
            if not line.strip():
                continue
            try:
                ts = int(line.split("\t", 1)[0])
            except ValueError as exc:
                raise RuntimeError(f"Некорректная строка staged: {line[:80]!r}") from exc
            if first_new_ts is None:
                first_new_ts = ts
            if ts <= last_new_ts:
                raise RuntimeError(
                    f"Нарушен порядок/дубликат ts: {ts} <= {last_new_ts}"
                )
            last_new_ts = ts
            lines.append(line)
            new_rows += 1

    if not lines:
        return 0

    with source.open("rb+") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 1))
        last_byte = fh.read(1)
        fh.seek(0, 2)
        if last_byte != b"\n":
            fh.write(b"\n")
            size += 1

    # Пишем одним буфером: 2 дня 1s-данных ~200-300 МБ.
    payload = "".join(lines).encode("utf-8")
    with source.open("ab") as fh:
        fh.write(payload)
    return new_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--end", default=None, help="DD.MM.YYYY; по умолчанию вчера UTC")
    parser.add_argument(
        "--staging-root", type=Path, default=STAGING_ROOT,
        help="временный каталог (по умолчанию /tmp/opencode/levels_update)",
    )
    args = parser.parse_args()

    source: Path = args.source
    if not source.exists():
        print(f"Ошибка: нет файла {source}", file=sys.stderr)
        return 1

    symbol = args.symbol.upper()
    last_ts = _last_ts_ms(source)
    last_day = datetime.fromtimestamp(last_ts / 1000.0, timezone.utc).date()
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    end_day = _parse_ddmmyyyy(args.end) if args.end else yesterday
    end_day = min(end_day, yesterday)
    start_day = last_day + timedelta(days=1)

    print(f"Источник: {source}")
    print(f"Последний ts: {last_ts} ({datetime.fromtimestamp(last_ts/1000, timezone.utc)})")
    print(f"Недостающие дни: {start_day} .. {end_day}")
    if start_day > end_day:
        print("Данные уже актуальны, дозагрузка не требуется.")
        return 0

    dl = _load_downloader()
    symbol_dir = args.staging_root / symbol
    symbol_dir.mkdir(parents=True, exist_ok=True)
    staged_path = symbol_dir / "aggregate_1s.csv"
    if staged_path.exists():
        staged_path.unlink()

    days = []
    cur = start_day
    while cur <= end_day:
        days.append(cur)
        cur += timedelta(days=1)

    total_bars = 0
    try:
        dl.validate_futures_symbol(symbol)
    except Exception as exc:  # noqa: BLE001
        print(f"Предупреждение: проверка символа через API не удалась: {exc}")

    for idx, day in enumerate(days, start=1):
        date_str = day.strftime("%Y-%m-%d")
        temp_gz = symbol_dir / f".{symbol}_{date_str}.csv.gz.part"
        try:
            print(f"[{idx}/{len(days)}] {date_str}: скачивание...", flush=True)
            available = dl.download_day(symbol, day, temp_gz)
            if not available:
                raise RuntimeError(f"файл за {date_str} отсутствует на public.bybit.com")
            bars = dl.process_day_file(temp_gz)
            if not bars:
                raise RuntimeError(f"нет валидных сделок за {date_str}")
            dl.write_bars(staged_path, bars, append=staged_path.exists())
            total_bars += len(bars)
            print(f"  агрегировано 1s-баров: {len(bars):,}", flush=True)
        finally:
            if temp_gz.exists():
                temp_gz.unlink()

    if not staged_path.exists() or total_bars == 0:
        print("Ошибка: нечего дописывать.", file=sys.stderr)
        return 1

    # Финальная проверка и дозапись в источник.
    appended = _append_staged(source, staged_path, last_ts)
    final_ts = _last_ts_ms(source)
    print(f"Дописано строк: {appended:,}")
    print(
        f"Новый последний ts: {final_ts} "
        f"({datetime.fromtimestamp(final_ts/1000, timezone.utc)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
