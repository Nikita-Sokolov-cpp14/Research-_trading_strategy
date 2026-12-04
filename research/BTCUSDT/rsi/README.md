# RSI research (BTCUSDT, 2 года)

## Что построено

- 1s-данные `/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv` агрегированы в **5m-бары**
  (235 296 баров, 2024-09-01 .. 2026-11-26).
- 5m-бары ресемплируются в **15m** и **1h**.
- Базовая версия: **RSI(14) по Wilder** на close.
- Сигналы:
  - long: RSI пересекает **30 снизу вверх**;
  - short: RSI пересекает **70 сверху вниз**.
- Проверка: event study на горизонтах 1/3/6/12 баров + простая стратегия
  с фиксированным выходом через 12 баров, одна позиция, fee 16 bps/сторона.

## Результаты базовой версии

| TF | Баров | Long сигналов | Short сигналов | Long mean 12b | Short mean 12b | Hit long/short | Strategy net | Trades | Win | PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5m | 235 296 | 2 915 | 2 798 | −0.022% | 0.000% | 49.9 / 52.1% | −1276.1% | 3 839 | 18.3% | 0.17 |
| 15m | 78 432 | 1 019 | 962 | +0.035% | +0.014% | 54.5 / 49.8% | −393.1% | 1 317 | 31.4% | 0.41 |
| 1h | 19 608 | 308 | 285 | −0.000% | −0.025% | 52.3 / 50.2% | −130.4% | 382 | 37.7% | 0.56 |

`Strategy net` — сумма PnL сделок в процентных пунктах, не компаундинг;
фиксированный выход через 12 баров, поэтому это грубая проверка, а не
оптимизированная стратегия.

## Вывод

Классическая RSI(14) с порогами 30/70 на BTC 2 года **не даёт устойчивого
standalone edge**:

- на 5m — шум и огромный оборот, комиссии убивают результат;
- на 15m long-среднее слегка положительное, но short-среднее тоже
  положительное (short-сигнал не работает);
- на 1h hit ~51%, spread ~0.025% — слишком мало для комиссии 0.32% round-trip.

RSI как жёсткое правило 30/70 — слабый инструмент на ликвидном BTC.
Перспективы есть только как у **фичи/фильтра**, а не самостоятельной стратегии.

## Перспективы

1. **RSI как признак вероятностной модели**, а не hard-rule. В 4h-модели
   режимов RSI-значение/производные могут добавиться к price/flow/OI фичам.
2. **Multi-timeframe**: HTF-тренд (1h/4h) + LTF-RSI (5m/15m) для входа.
   Например, long только при HTF uptrend и RSI-отскоке.
3. **Divergence**: цена делает lower low, RSI — higher low; с подтверждением
   по объёму/flow. Классическая RSI-дивергенция требует подтверждения.
4. **Адаптивность**: период/пороги от волатильности, RSI на лог-доходностях
   или ATR-нормализованных изменениях, а не на сыром close.
5. **Фильтры режима**: RSI в flat/mean-reverting режиме, не в сильном тренде;
   комбинация с PFD/flow/OI.
6. **Walk-forward оптимизация** периода/порогов с purge и учётом комиссий;
   текущий результат — только baseline, без подбора.

## Спецификация RSI-фильтра для 15m

Отдельный документ **`RSI_15M_FILTER.md`** — точное описание фильтра
входов `RSI(14) < 50` на 15m для переноса в C++:

- формула и инициализация RSI (рекурсия от первого delta, не SMA-затравка);
- построение 15m-баров и выравнивание по времени без lookahead;
- C++ референс `Rsi14` и правило `allows_entry()`;
- граничные случаи (NaN, гэпы, `== 50`);
- эталонные значения: `rsi15_unit_vector.csv`, `rsi15_entry_reference.csv`;
- результаты применения к стратегии S1 на 9 чужих short-окнах
  (+5.74% → +13.23%, PF 1.16 → 1.48).

Фильтр зафиксирован в `research/BTCUSDT/out/wf_short_regime/S1_rsi15.yaml`, прогон —
`research/BTCUSDT/out/wf_short_regime/validate_s1_rsi.py`.

## Файлы

```
research/BTCUSDT/rsi/rsi_research.py
research/BTCUSDT/rsi/rsi_summary.csv
research/BTCUSDT/rsi/rsi_event_horizons.csv
research/BTCUSDT/rsi/README.md
research/BTCUSDT/rsi/RSI_15M_FILTER.md
research/BTCUSDT/rsi/rsi15_unit_vector.csv
research/BTCUSDT/rsi/rsi15_entry_reference.csv

research/BTCUSDT/out/rsi/
  rsi_1h.png / .svg
  rsi_signals_1h.csv
  rsi_trades_1h.csv
```

Общие модули: `research/BTCUSDT/market_data.py` (5m-кэш), `research/BTCUSDT/indicator_eval.py`
(event study + fixed-horizon strategy).
