# 05. Исследования входных фильтров

Общая методика всех исследований:
1. **Event study** по базовым сделкам: сколько входов попадает под условие,
   их TP/SL/timeout, `cut-net`, p-value (Welch t-test / Mann-Whitney).
2. **Полный бэктест** `simulate_market` по отфильтрованным сигналам — важно
   из-за одной позиции на конфиг: удаление сделки может изменить всю
   последующую цепочку входов (эффект перестройки последовательности).
3. Критерии устойчивости: положительный Δnet в полном бэктесте, оба года
   (или доступные годы) плюс, сохранение TP, улучшение/неухудшение DD и
   maxLossStreak, плато соседних порогов/ТФ; для limit-пар — проверка в
   limit N=5/T=5. p-value не скорректированы на множественность.

## 5.1. Контр-трендовый RSI14 (`modeling/trend_filter`)

Подробный отчёт: [`modeling/trend_filter/README.md`](../modeling/trend_filter/README.md).

- RSI14 Wilder на ТФ `5m, 15m, 30m, 1h, 2h, 4h, 8h, 1d`.
- Long блокируется при `RSI < 25/30/35/40`; short — при `RSI > 60/65/70/75`.
- Исторический (pre-causal) отбор дал 5 фильтров, внедрённых как `extraRsi`:
  DOGE_S1 4h RSI>70 (+22.47), JUP_SC2 1h RSI<40 (+26.63),
  MNT_FL1 1d RSI<40 (+18.72), XRP_XC4 8h RSI>70 (+19.26),
  BTC_F1t3 30m RSI<35 (+14.18).
- **Причинный аудит** (после исправления look-ahead маппинга старших ТФ,
  `modeling/continuation_filter/out/extra_rsi_causal_audit.csv`):

| Конфиг | no_extra net | old_extra net | causal_extra net | Вывод |
|---|---:|---:|---:|---|
| BTC_F1t3 | 11.43 | 25.61 | 19.15 | полезен (+7.72); limit 18.22→25.06 |
| DOGE_S1 | 57.94 | 80.41 | 54.35 | по net слегка вредит (−3.59), но DD 25.57→19.26, maxLoss 22→18 |
| JUP_SC2 | 30.92 | 58.62 | 37.63 | полезен (+6.71) |
| MNT_FL1 | 8.43 | 27.15 | 16.44 | полезен (+8.01), DD 14.19→12.05 |
| XRP_XC4 | 59.06 | 78.32 | 61.89 | слабый (+2.83), TP 16→14 |

Старые числа были завышены look-ahead в `extraRsi`; live `.ini` не менялись.

## 5.2. Continuation-фильтры (отсечка входа в продолжение тренда)

Подробно: [`modeling/continuation_filter/README.md`](../modeling/continuation_filter/README.md),
C++ спецификация (архив): [`modeling/continuation_filter/integration/README.md`](../modeling/continuation_filter/integration/README.md).

### Что было исправлено

Ранняя версия `prepare.py` использовала
`q = ((ts - 1) // tf_ms) * tf_ms`, что для `interval_sec=60` (и старших ТФ
при 300s) брало ещё не закрытый бар → look-ahead. Все результаты пересчитаны
с правилом `D = конец бакета`, `q = ((D // tf_ms) - 1) * tf_ms` — подробно в
[`06-causal-alignment.md`](06-causal-alignment.md).

### Итог по шести выбранным конфигам (причинные данные)

| Конфиг | Напр. | Условие блокировки | Статус | Market Δ | Limit N5/T5 Δ |
|---|---|---|---|---:|---:|
| NEAR_NL1 | short | `pct_stretch_2h_ema20 < -0.005` | подтверждён | **+41.64** | **+42.77** |
| BCH_FB1 | short | `drawdown_60m < -0.010` | подтверждён | **+13.55** | **+10.11** |
| BTC_S1 | short | `atr_stretch_15m_ema50 < -2.0` | подтверждён | **+19.88** | **+17.99** |
| DOGE_R1 | long | `ret_240m > 0.08` | подтверждён (малая выборка) | **+10.70** | market-only |
| XRP_XC4 | short | `atr_stretch_8h_ema50 < -1.5` | кандидат, не подтверждён | +13.91 | market-only |
| JUP_RJ2 | short | — | не подтверждён | — | market-only |

- Исходный `XRP_XC4 streak_dn_30m>=2` после исправления стал вредным
  (−15.65); `JUP_RJ2 streak_dn_15m>=3` нестабилен по годам.
- По остальным 13 конфигам см. `out/recommendations_all.csv`,
  `backtests_all_families_merged.csv`, `out/refined_selected_causal.csv`;
  там же OP_RS1 с причинным `streak_dn_30m >= 2` (+17.58).
- **Решение 25.12.2026:** continuation-фильтры в live не внедрять; папка
  `integration/` — исследовательский материал/архив.

## 5.3. Medium-candle фильтр (все 19 конфигов)

Подробно: [`modeling/continuation_filter/MEDIUM_CANDLE.md`](../modeling/continuation_filter/MEDIUM_CANDLE.md),
скрипт: `modeling/continuation_filter/medium_candle_grid.py`.

Определение: на ТФ `T` считается размер свечи (`|close-open|` без фитилей или
`high-low` с фитилями) и сравнивается со средней свечой за предыдущие `L`
баров. Свеча «средняя», если `band_lo*avg <= size <= band_hi*avg`.
Направление — `close vs open`; считается длина серии подряд идущих средних
свечей в направлении входа (long — бычьи, short — медвежьи); вход блокируется
при длине `>= N`.

Сетка: `T=5m…1d`, `N=2…8`, `L=20/50`, band `0.5–1.5 / 0.75–1.25 / 0.5–2.0`,
фитили да/нет → **12 768** полных бэктестов.

Ключевые результаты:

| Конфиг | Лучшее условие | Δnet | TP | DD / maxLoss | Статус |
|---|---|---:|---|---:|---|
| **OP_RS1** | 2h, range, L50, band 0.5–1.5, N2 | **+27.49** | 27→26 | 17.86→13.91 / 16→13 | сильный кандидат |
| NEAR_NL1 | 1d, range, L20, band 0.5–1.5, N2 | +17.20 | 32→29 | 16.53→16.53 / 12→11 | кандидат |
| JUP_SC2 | 30m, range, L50, band 0.5–2.0, N2 | +13.91 | 20→20 | 13.58→11.44 / 11→10 | кандидат |
| ADA_AD1 | 4h, range, L20, band 0.5–2.0, N3 | +12.84 | 8→8 | 10.70→9.63 / 10→9 | кандидат |
| BCH_FB1 | 4h, range, L50, band 0.5–2.0, N2 | +12.84 | 29→29 | 8.56→7.01 / 8→6 | кандидат |
| ETH_V5 | 30m, range, L20, band 0.5–2.0, N2 | +10.00 | 12→12 | 9.84→8.20 / 12→10 | кандидат |
| BTC_S1 / OP_FS1 / JUP_RJ2 / MNT_FL1 / DOGE_R1 / DOT_DL1 / XRP_XC4 | разные | +3.2…+9.2 | — | — | слабые |
| ZRO_ZL2, DOGE_S1, PEPE_F1, BTC_F1t3, ZRO_ZS1, MNT_RB3 | — | — | — | — | не подтверждены |

Наблюдения: универсального фильтра нет; фитили чаще дают максимум, но без
фитилей выше доля положительных условий; N=2 даёт основную массу событий;
`4h/2h/1d/15m` сильнее `5m/8h`. В live не внедрялось; нужна OOS/портфельная
проверка.

## 5.4. RSI в продолжение тренда (JUP / OP / DOGE)

Подробно: [`modeling/continuation_filter/RSI_CONTINUATION.md`](../modeling/continuation_filter/RSI_CONTINUATION.md).

Проверено зеркало контр-трендового RSI:
long блокируется при `RSI14(T) > threshold` (55…80), short — при
`RSI14(T) < threshold` (45…20), `T=5m…1d` (288 бэктестов на 6 конфигах).

- Положительны только 46/211 условий с `cut_n≥3`; оба года положительны у
  17 (8.1%).
- Отдельные точки: DOGE_R1 `1d RSI>60` +9.05 (теряет 9 TP);
  DOGE_S1 `5m RSI<45` +5.67 (TP сохранены, но DD/серия без улучшения, порог
  изолирован); OP_RS1 `1d RSI<45` +24.77, но 2026 отрицательный;
  OP_FS1 `2h RSI<30` +7.62, 2025 минус; JUP_RJ2 `2h RSI<35` +5.35 (8 сделок);
  JUP_SC2 — не подтверждён.
- Вывод: перенос counter-trend RSI на продолжение тренда не улучшает
  ситуацию; развивать medium-candle/волатильностные признаки перспективнее.

## 5.5. Что применять / не применять сейчас

| Направление | Статус | Решение |
|---|---|---|
| Live `extraRsi` (5 фильтров) | уже в `symbols/*.ini` | оставить; помнить о причинном аудите и пересчитать live-метрики |
| Continuation-фильтры (6) | исследование | **не внедрять** в текущем виде |
| Medium-candle (OP_RS1 и др.) | исследование | кандидаты на дальнейшую OOS/портфельную проверку, **не внедрять** |
| RSI continuation | исследование | отрицательный результат, не внедрять |
| Уровни BTC 15m | исследование | не торговать при 16 bps |
| TradingView UT Bot | исследование | только повод проверять daily-подход, не готовая стратегия |

Подробные файлы результатов:
- `modeling/trend_filter/README.md`, `events_all.csv`, `backtests_all.csv`;
- `modeling/continuation_filter/README.md`, `events_continuation.csv`,
  `backtests_all_families_merged.csv`, `out/refined_selected_causal.csv`,
  `out/limit_validation_causal.csv`, `out/limit_validation_bch_causal.csv`,
  `out/extra_rsi_causal_audit.csv`;
- `modeling/continuation_filter/out/medium_candle_*.csv`;
- `modeling/continuation_filter/out/rsi_continuation_*.csv`.
