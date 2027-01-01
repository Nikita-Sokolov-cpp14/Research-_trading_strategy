# Research Trading Strategy (PFD)

Исследовательский репозиторий стратегии **PFD (Price-Flow Divergence)** на
1s-данных Bybit: генерация сигналов, бэктест, walk-forward оптимизация,
дневные режимы `ema_20_100_c3`, портфель из 13 пар / 19 конфигов, моделирование
лимитных ордеров и исследования фильтров входа.

> **Актуальное состояние (31.12.2026):** live-конфиги `symbols/*.ini`
> не менялись при последних исследованиях фильтров. Continuation-фильтры в
> live **не внедрялись**. Данные 1s обновлены до **2026-12-30 23:59 UTC**
> (13 пар). Последняя зафиксированная live-сводка в `modeling/all_pairs_select`
> построена на данных до **2026-12-19** и требует пересмотра с учётом
> причинного аудита `extraRsi` (см. ниже). Сверка новой live-версии
> (старт 22.12.2026) выполнена на данных до 30.12.2026 —
> [`results/live_reconciliation_2026-12-22_30.md`](../results/live_reconciliation_2026-12-22_30.md).

## С чего начать

| Документ | Что внутри |
|---|---|
| [`docs/01-overview.md`](01-overview.md) | Архитектура репозитория, основные сущности и поток данных |
| [`docs/02-data-pipeline-and-backtest.md`](02-data-pipeline-and-backtest.md) | Данные, PFD-пайплайн, режимы, бэктест, комиссии, market/limit-модель |
| [`docs/03-live-portfolio.md`](03-live-portfolio.md) | Текущая live-политика, метрики, веса, `extraRsi`, сверка с live |
| [`docs/04-configs.md`](04-configs.md) | Все 19 конфигов / 13 пар, параметры, фильтры, статусы |
| [`docs/05-filter-research.md`](05-filter-research.md) | Все исследования фильтров: counter-trend RSI, continuation, medium candle, RSI continuation |
| [`docs/06-causal-alignment.md`](06-causal-alignment.md) | Причинное выравнивание баров/ТФ и типичные ошибки look-ahead |
| [`docs/07-reproducibility.md`](07-reproducibility.md) | Окружение, данные, команды запуска и карта результатов |
| [`docs/08-other-studies.md`](08-other-studies.md) | Уровни BTC 15m, TradingView UT Bot, per-pair исследования |
| [`docs/09-decisions-and-next-steps.md`](09-decisions-and-next-steps.md) | Журнал решений, ограничения и план дальнейшей работы |

## Ключевые факты

### Live-портфель (снимок на данных до 19.12.2026)

- **13 пар / 19 конфигов**, каждый конфиг торгует только внутри своего
  дневного режима `ema_20_100_c3`; одна позиция на конфиг; веса: `0.5` у ADA,
  DOT, NEAR, остальные `1.0`.
- **Исполнение:** limit + market (N=5 тиков, T=5 с) для **BTC, BCH, ETH, NEAR,
  DOT**; market-only для остальных 8 пар. Комиссии: market **16 bps**/сторона,
  limit **6.4 bps**/сторона.
- **Последняя зафиксированная сводка:** net **+689.96 п.п.**, PF **1.583**,
  MaxDD **38.11 п.п.**, макс. серия убытков **24**, **1731** сделка,
  покрытие **52.28%** (период 2024-10-31 .. 2026-12-19).
- В live уже добавлены 5 `extraRsi`-фильтров контр-тренда: DOGE_S1 (4h RSI>70),
  JUP_SC2 (1h RSI<40), MNT_FL1 (1d RSI<40), XRP_XC4 (8h RSI>70),
  BTC_F1t3 (30m RSI<35).
- **Важно:** цифра +689.96 получена в research-модели с прежней (непричинной)
  привязкой `extraRsi` к старшим ТФ. Причинный аудит показал меньший эффект
  (у DOGE_S1 по net даже небольшой минус, у XRP_XC4 лишь +2.83). Текущий C++
  использует закрытые бары; live-оценку нужно пересчитать. Подробности —
  [`docs/03-live-portfolio.md`](03-live-portfolio.md).

### Главные результаты исследований фильтров

1. **Counter-trend RSI (`modeling/trend_filter/README.md`):** на исторической
   выборке сильные улучшения дали DOGE_S1, JUP_SC2, MNT_FL1, XRP_XC4,
   BTC_F1t3; они и внедрены как `extraRsi`. После причинного исправления
   эффект меньше (см. `docs/05-filter-research.md`).
2. **Continuation-фильтры (`modeling/continuation_filter/README.md`):** после
   исправления look-ahead в старших ТФ подтверждённые кандидаты — NEAR_NL1,
   BCH_FB1, BTC_S1 (проверены в limit N5/T5), DOGE_R1 (малая выборка);
   XRP_XC4 — только кандидат, JUP_RJ2 — не подтверждён. **В live не
   внедрялись.** Пакет интеграции и точная спецификация —
   [`modeling/continuation_filter/integration/README.md`](../modeling/continuation_filter/integration/README.md)
   (архив/исследование, не руководство к немедленному внедрению).
3. **Medium-candle фильтр (все 19 конфигов):**
   [`modeling/continuation_filter/MEDIUM_CANDLE.md`](../modeling/continuation_filter/MEDIUM_CANDLE.md).
   Лучший сильный кандидат — **OP_RS1**: `2h`, с фитилями, `L=50`,
   band `0.5–1.5`, `N=2` → Δnet **+27.49**, TP 27→26, DD 17.86→13.91.
   Кандидаты среднего уровня: NEAR_NL1 (+17.20), JUP_SC2 (+13.91),
   ADA_AD1 (+12.84), BCH_FB1 (+12.84), ETH_V5 (+10.00). В live не внедрялись.
4. **RSI в продолжение тренда (JUP/OP/DOGE):**
   [`modeling/continuation_filter/RSI_CONTINUATION.md`](../modeling/continuation_filter/RSI_CONTINUATION.md).
   Не улучшает ситуацию: положительны только 46/211 условий с `cut_n≥3`,
   оба года плюс лишь у 17. Отдельные слабые точки — DOGE_S1 5m<45 (+5.67),
   DOGE_R1 1d>60 (+9.05, теряет 9 TP), OP_RS1 1d<45 (+24.77, но 2026 минус).
5. **Другие направления:** уровни BTC 15m (`levels/README.md`) не дают
   устойчивого плюса при 16 bps; TradingView UT Bot/JohnScript
   (`trading_view/README.md`) интересен только на дневном ТФ и требует
   дальнейшей проверки.

## Структура репозитория

```text
.
├── pfd_optimizer/              # ядро PFD: агрегация, индикатор, бэктест, walk-forward
├── research/
│   ├── coverage/               # портфель 19 конфигов / 13 пар, CONFIGS, generate_portfolio.py
│   ├── <SYM>/                  # исследования по парам, режимы regime_lsfb, tools/
│   ├── correlation/            # корреляция конфигов
│   ├── PAIRS.md                # реестр статусов пар
│   └── multi_pair/             # мультипарные исследования
├── modeling/
│   ├── all_pairs/              # market vs limit (N=10/T=5) по 13 парам
│   ├── all_pairs_select/       # выбор политики limit/market, текущий live-снимок
│   ├── BTCUSDT/                # detail-модель лимитных ордеров, limit_model.py
│   ├── JUPUSDT/                # разбор фильтров SC2/RJ2
│   ├── trend_filter/           # контр-трендовый RSI14-фильтр по всем конфигам
│   ├── continuation_filter/    # continuation-, medium-candle-, RSI-continuation-исследования
│   └── ...
├── symbols/                    # live .ini конфиги 13 пар
├── data/                       # скрипты загрузки/агрегации 1s данных
├── levels/                     # исследование горизонтальных уровней BTCUSDT 15m
├── trading_view/               # разбор TradingView-скриптов и UT Bot
├── results/                    # сверки live/research
├── readme.md                   # каноническая модель PFD (RU)
├── AGENTS.md                   # краткие правила работы с репозиторием
├── docs/README.md              # обзорный индекс документации проекта
```

## Быстрый запуск

Требуется Python 3.12 и пакеты `numpy pandas tqdm pyyaml` (для части
исследовательских скриптов также `scipy`). Готового `requirements.txt` и
автотестов нет; проверка — smoke-run на срезе данных.

```bash
pip install numpy pandas tqdm pyyaml scipy

# smoke-run walk-forward оптимизатора (минимальный конфиг — в AGENTS.md)
head -n 300001 data/BTCUSDT_short_new/aggregate_1s.csv > /tmp/slice.csv
python3 -c "from pfd_optimizer.walk_forward import optimize; \
print(optimize('cfg.yaml', '/tmp/slice.csv', '/tmp/pfd_out'))"
```

Данные 1s хранятся вне репозитория:
`/media/sokolovna/D/crypto_data/research_trading_strategy/data/<SYMBOL>/aggregate_1s.csv`.
Подробные команды обновления данных, пересборки режимов, запуска фильтров и
портфельных скриптов — в [`docs/07-reproducibility.md`](07-reproducibility.md).

## Основные правила и ограничения

- Все сигналы и фильтры должны считаться **причинно**: на момент решения
  доступны только бары, закрытые к концу сигнального интервала. Правило и
  формулы — [`docs/06-causal-alignment.md`](06-causal-alignment.md),
  полная C++-спецификация — [`modeling/continuation_filter/integration/CPP_SPEC.md`](../modeling/continuation_filter/integration/CPP_SPEC.md).
- Одна позиция на конфиг; сигналы во время открытой позиции игнорируются;
  противоположные сигналы не закрывают сделку.
- Комиссии по умолчанию: market **16 bps/сторона**, limit **6.4 bps/сторона**.
- Результаты исследований — историческая статистика, не гарантия будущей
  доходности; p-value не скорректированы на множественность проверок.
- Перед изменением `symbols/*.ini` или внедрением новых фильтров требуется
  отдельное решение; документация и исследовательские папки не меняют live
  автоматически.

## Подробные отчёты по исследованиям

- [`readme.md`](../readme.md) — каноническое описание модели PFD.
- [`modeling/all_pairs_select/POLICY.md`](../modeling/all_pairs_select/POLICY.md) —
  принятая политика limit/market и текущий live-снимок.
- [`modeling/all_pairs_select/README.md`](../modeling/all_pairs_select/README.md) —
  сравнение политик, OOS, гибрид.
- [`modeling/all_pairs/README.md`](../modeling/all_pairs/README.md) — глобальная
  проверка limit N=10/T=5 и сплитов.
- [`modeling/BTCUSDT/README.md`](../modeling/BTCUSDT/README.md) — модель
  лимитных ордеров.
- [`modeling/trend_filter/README.md`](../modeling/trend_filter/README.md) —
  контр-трендовый RSI-фильтр по 19 конфигам.
- [`modeling/continuation_filter/README.md`](../modeling/continuation_filter/README.md) —
  причинный пересчёт continuation-фильтров.
- [`modeling/continuation_filter/MEDIUM_CANDLE.md`](../modeling/continuation_filter/MEDIUM_CANDLE.md) —
  medium-candle фильтр по всем 19 конфигам.
- [`modeling/continuation_filter/RSI_CONTINUATION.md`](../modeling/continuation_filter/RSI_CONTINUATION.md) —
  RSI в продолжение тренда.
- [`modeling/continuation_filter/integration/README.md`](../modeling/continuation_filter/integration/README.md) —
  пакет C++-интеграции (архив/исследование).
- [`research/coverage/README.md`](../research/coverage/README.md) — портфель и
  покрытие 19 конфигов.
- [`research/PAIRS.md`](../research/PAIRS.md) — реестр пар и статусов.
- [`results/live_reconciliation_2026-12-14_20.md`](../results/live_reconciliation_2026-12-14_20.md) —
  сверка live и research (JUP, 14–20.12.2026).
- [`results/live_reconciliation_2026-12-22_30.md`](../results/live_reconciliation_2026-12-22_30.md) —
  сверка новой live-версии (22–30.12.2026, данные до 30.12.2026).
- [`levels/README.md`](../levels/README.md), [`trading_view/README.md`](../trading_view/README.md) —
  отдельные исследования.
- [`AGENTS.md`](../AGENTS.md) — краткая техническая памятка по репозиторию.
