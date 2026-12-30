# 01. Обзор проекта и архитектура

Этот репозиторий — исследовательская база для стратегии **PFD
(Price-Flow Divergence)** на рыночных данных Bybit. Он не содержит live-кода
исполнения ордеров (он в отдельном проекте
`/home/sokolovna/HFT/trading_strategy`), но содержит:

- ядро расчёта PFD-сигналов и walk-forward оптимизации (`pfd_optimizer/`);
- исследования по отдельным парам и рыночным режимам (`research/<SYM>/`);
- портфельные исследования 13 пар / 19 конфигов (`research/coverage/`,
  `modeling/all_pairs*`);
- моделирование лимитных ордеров и комиссий (`modeling/BTCUSDT/limit_model.py`);
- исследования входных фильтров (`modeling/trend_filter/`,
  `modeling/continuation_filter/`);
- live-конфиги пар (`symbols/*.ini`);
- отдельные研究-ветки: уровни на BTC 15m (`levels/`) и разбор
  TradingView-скриптов (`trading_view/`).

## Поток данных и решений

```text
1s Bybit aggregate_1s.csv (внешний диск)
          │
          ├──► дневные бары ──► режимы ema_20_100_c3 (flat/short/long/rebound)
          │
          └──► агрегация интервалов (60s / 300s)
                    │
                    ▼
          PFD-компоненты: pz, intz, comb, flow, ...
                    │
                    ▼
          сигнал PFD (reversal / momentum, sigma, pzWeight/intzWeight, confirm)
                    │
          ┌─────────┴───────────────────────────────┐
          │ существующие гейты:                     │
          │  • built-in RSI (allow-условие)         │
          │  • regimeGate (дневной режим)           │
          │  • extraRsi (block контр-тренда)        │
          │  • новые continuation-фильтры (пока нет)│
          └─────────┬───────────────────────────────┘
                    ▼
          вход: market или limit+market; выход TP/SL/timeout/gap
                    │
                    ▼
          метрики: net, TP/SL, DD, серия, PF, покрытие
```

## Карта каталогов

| Путь | Назначение |
|---|---|
| `pfd_optimizer/` | Основной пакет: загрузка данных, `aggregate_intervals`, `compute_pfd_components`, `compute_regime_features`, `compute_signals_from_components`, `run_backtest`, `metrics`, `walk_forward.optimize` |
| `research/coverage/` | Определения `CONFIGS` (19 конфигов / 13 пар), `generate_portfolio.py` (сделки в своих режимах), `analyze_portfolio.py`, портфельные метрики и графики |
| `research/<SYM>/` | Per-pair исследования: режимы `regime_lsfb`, tools, README, `WORKING_CONFIGS.md` |
| `research/correlation/` | Корреляция конфигов и портфельные эффекты |
| `modeling/all_pairs/` | Сравнение market vs limit (T=5, N=10) по всем 13 парам; сплиты N |
| `modeling/all_pairs_select/` | Выбор политики limit/market по парам, OOS, гибрид, текущий live-снимок |
| `modeling/BTCUSDT/` | Модель исполнения limit-ордеров `limit_model.py`, свипы N/T |
| `modeling/JUPUSDT/` | Детальный разбор контр-трендовых фильтров JUP SC2/RJ2 |
| `modeling/trend_filter/` | Контр-трендовый RSI14-фильтр по 19 конфигам (основа live `extraRsi`) |
| `modeling/continuation_filter/` | Причинный аудит continuation-фильтров, medium-candle по 19 конфигам, RSI-continuation, пакет C++-интеграции |
| `symbols/*.ini` | Live-конфигурации 13 пар: инструмент, торговля, `[RSI]`, `[Regime]`, PFD-секции, `extraRsi` |
| `data/` | Скрипты загрузки 1s данных и агрегации; сами данные на внешнем диске |
| `levels/` | Отдельное исследование горизонтальных уровней BTCUSDT 15m |
| `trading_view/` | Разбор TradingView-скриптов, UT Bot/JohnScript, проверки на Python |
| `results/` | Сверки live vs research |
| `PFD_MODEL.md` | Каноническая спецификация PFD (RU) |
| `AGENTS.md` | Краткая памятка по репозиторию, данным и подводным камням |

## Основные понятия

- **1s aggregate**: агрегированный 1s-бар Bybit (`ts`, `open`, `high`, `low`,
  `close`, `buy_vol`, `sell_vol`, `trade_count`, `vwap`). Основной research-
  лоадер читает все колонки, кроме `open` и `trade_count`, чтобы экономить
  память; для свечных исследований medium-candle open загружается отдельно.
- **Интервал сигнала** (`intervalSec`): 60 или 300 секунд. Сигнал формируется
  на закрытии интервала; цена входа в research — `close_last` последней 1s-свечи.
- **PFD-сигнал**: `comb = pz - intz` с весами `pzWeight`/`intzWeight`; режимы
  `reversal` / `momentum`, направление `long`/`short`, подтверждение
  `confirmIntervals`, порог `sigma`.
- **Режим `ema_20_100_c3`**: дневная классификация `flat`, `short`, `long`,
  `rebound` по дневным OHLC и EMA20/EMA100; каждый конфиг применяется только
  внутри периодов своего режима. Файлы:
  `research/<SYM>/regime_lsfb/regime_periods_ema_20_100_c3.csv` (для BTC —
  `research/BTCUSDT/out/regime_lsfb/...`).
- **Одна позиция на конфиг**: сигналы во время открытой позиции игнорируются;
  противоположные сигналы не закрывают сделку.
- **Метрики**: `net` — сумма процентных доходностей сделок (не компаундинг);
  DD — по кривой суммы; серия — подряд идущие убыточные сделки; PF, win rate,
  coverage — по портфелю.
- **Исполнение**: market 16 bps/сторона; limit 6.4 bps/сторона. Принятая
  live-политика: limit N=5/T=5 для BTC, BCH, ETH, NEAR, DOT; market-only для
  остальных 8 пар.

## Связанные документы

- Детали данных, пайплайна и бэктеста — [`02-data-pipeline-and-backtest.md`](02-data-pipeline-and-backtest.md)
- Live-портфель — [`03-live-portfolio.md`](03-live-portfolio.md)
- Все конфиги — [`04-configs.md`](04-configs.md)
- Фильтры — [`05-filter-research.md`](05-filter-research.md)
- Причинное выравнивание — [`06-causal-alignment.md`](06-causal-alignment.md)
- Воспроизводимость — [`07-reproducibility.md`](07-reproducibility.md)
