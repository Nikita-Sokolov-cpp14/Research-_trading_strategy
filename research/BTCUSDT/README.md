# BTCUSDT — исследования

Сюда перенесены все наработки по BTCUSDT. Общие модули:

- `market_data.py` — 5m-кэш из 2-летнего 1s-файла
  (`/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv`), ресемпл в 15m/1h.
- `indicator_eval.py` — event study и стратегия с фиксированным выходом.

Запуск скриптов из корня репозитория:

```bash
PYTHONPATH=.:research/BTCUSDT python3 research/BTCUSDT/<...>.py
```

## Структура

Рабочие конфигурации с метриками и путями — в
[`WORKING_CONFIGS.md`](WORKING_CONFIGS.md).

| Путь | Что |
|---|---|
| `WORKING_CONFIGS.md` | индекс рабочих конфигураций (режим — название — путь) |
| `C1_params.yaml` | канонический C1 (short-only, EMA180 + vol_ratio) |
| `S1_rsi15_params.yaml` | канонический S1 + RSI<50 15m |
| `rsi/` | базовое исследование RSI(14), спецификация фильтра для C++ |
| `macd/` | базовое исследование MACD(12,26,9) |
| `regime_checks/` | проверка S1_rsi15 по режимам (short/rebound/long/flat) |
| `long/` | long-режим: walk-forward, OOS, RSI, short-grid, произвольный период |
| `rebound/` | rebound-режим: walk-forward, OOS, RSI, exit-grid по hold |
| `flat/` | flat-режим: walk-forward, OOS, RSI, стабильность, годы |
| `out/` | исторические артефакты (gitignored): `regime_lsfb`, `wf_short_regime`, `c1_pfd_rsi_macd` и др. |

## Ключевые данные

- `/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv` — 1s-данные, 2024-09-01 .. 2026-11-26.
- `out/regime_lsfb/` — разметка режимов `ema_20_100_c3`, периоды, графики.
- `out/wf_short_regime/` — исследование short-режима, S1, S1_rsi15.
- Большие 1s-окна для тестов лежат в `/tmp/opencode/` и пересобираются
  скриптами `extract_*_windows.py` / `extract_target.py`.

## Итоги по режимам (при 16 bps)

| Режим | Результат | Где |
|---|---|---|
| short | S1_rsi15: +13.23% на 9 чужих окнах, PF 1.48 | `out/wf_short_regime` |
| flat | F1 long +22.99%, F2 short +17.48% на 14 окнах | `flat/` |
| long | long-only не работает; **short-grid LS1 +14.83%** на 9 окнах | `long/` |
| rebound | устойчивого плюса нет; лучшее — short 12ч + RSI>50, +4.83% (хрупко) | `rebound/` |
