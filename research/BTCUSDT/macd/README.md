# MACD research (BTCUSDT, 2 года)

## Что построено

- 1s-данные `/media/sokolovna/D/crypto_data/research_trading_strategy/data/BTCUSDT/aggregate_1s.csv` → **5m-бары**
  (235 296 баров, 2024-09-01 .. 2026-11-26).
- 5m-бары ресемплируются в **15m** и **1h**.
- Базовая версия: **MACD(12,26,9)**: EMA12 − EMA26, signal EMA9, histogram.
- Сигналы:
  - long: MACD пересекает signal снизу вверх;
  - short: MACD пересекает signal сверху вниз.
- Проверка: event study 1/3/6/12 баров + стратегия с фиксированным выходом
  через 12 баров, одна позиция, fee 16 bps/сторона.

## Результаты базовой версии

| TF | Баров | Long сигналов | Short сигналов | Long mean 12b | Short mean 12b | Hit long/short | Strategy net | Trades | Win | PF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5m | 235 296 | 9 475 | 9 474 | −0.001% | −0.000% | 49.1 / 49.5% | −3388.9% | 10 449 | 16.0% | 0.14 |
| 15m | 78 432 | 3 089 | 3 090 | +0.014% | +0.013% | 51.2 / 48.1% | −1064.7% | 3 458 | 26.5% | 0.34 |
| 1h | 19 608 | 759 | 760 | +0.017% | +0.035% | 50.3 / 46.9% | −250.0% | 854 | 38.8% | 0.61 |

`Strategy net` — сумма PnL сделок в процентных пунктах, не компаундинг;
фиксированный выход через 12 баров; это baseline, не оптимизация.

## Вывод

Базовый MACD-кроссовер на BTC **не даёт edge**:

- на 5m — почти чистый шум (hit ~49%), 10k сделок и огромные комиссии;
- на 15m long/short-средние почти одинаковы (+0.014 / +0.013%), short
  не работает;
- на 1h short-среднее положительное (+0.035%), hit short 46.9% — сигнал
  скорее контрпродуктивен;
- fees 0.32% round-trip значительно больше среднего движения на этих
  горизонтах.

MACD-кроссовер как самостоятельная стратегия на ликвидном BTC слаб.
Как фильтр/фича — перспективы есть.

## Перспективы

1. **Histogram slope / acceleration**, а не только пересечение линий:
   вход по ускорению гистограммы, подтверждение momentum.
2. **Zero-line + trend filter**: long только выше нуля и при HTF-тренде,
   short — ниже нуля.
3. **Multi-timeframe**: HTF MACD (4h/1D) задаёт режим, LTF MACD (5m/15m) —
   вход.
4. **Adaptive / zero-lag MACD**: адаптивные EMA, MACD на лог-цене или
   доходностях, нормализация на ATR/волатильность.
5. **Divergence**: price higher high, MACD lower high и наоборот; с
   подтверждением flow/volume/OI.
6. **MACD как фича вероятностной модели** (4h regime model) вместе с
   trade-flow, RSI, OI; hard-rule кроссовер можно не использовать.
7. **Walk-forward** подбор fast/slow/signal под горизонт и комиссии;
   текущие 12/26/9 — только baseline.

## Файлы

```
research/BTCUSDT/macd/macd_research.py
research/BTCUSDT/macd/macd_summary.csv
research/BTCUSDT/macd/macd_event_horizons.csv
research/BTCUSDT/macd/README.md

research/BTCUSDT/out/macd/
  macd_1h.png / .svg
  macd_signals_1h.csv
  macd_trades_1h.csv
```

Общие модули: `research/BTCUSDT/market_data.py` (5m-кэш), `research/BTCUSDT/indicator_eval.py`.
