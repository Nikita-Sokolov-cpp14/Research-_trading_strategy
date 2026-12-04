# Мультипарный скрининг по режимам `ema_20_100_c3`

Цель — грубо оценить, у каких из 30 торговых пар есть перспективы в разных
режимах, чтобы потом гонять по ним детальную методику (как для BTC/ETH).
Это **скрининг, а не финальный отбор**: данные 60-секундные, сетка урезана,
RSI-фильтра нет.

## Данные и метод

- Источник: `/media/.../research_trading_strategy/research/out/<PAIR>_60s.parquet`
  (60s-бары, 2024-09-01 .. **2026-11-15**). Не докачивал: для оценки 2026 года
  данных достаточно.
- 30 пар: 1000PEPE, AAVE, ADA, ARB, AVAX, BCH, BNB, BTC, DOGE, ENA, ETH, ICP,
  INJ, JUP, LINK, LTC, MNT, NEAR, ONDO, OP, SOL, SUI, TAO, UNI, WLD, XLM, XMR,
  XRP, ZEC, ZRO.
- Разметка режимов: дневные бары из 60s → `ema_20_100_c3` (тот же
  `regime_lib`, что для BTC/ETH). 806 дней, warmup 60 дней.
- Для каждого режима берутся **2 самых длинных периода**. На каждом
  запускается walk-forward (rolling, train/test подбирается по длине окна:
  от 8/5 до 30/10), сетка **9 216 конфигов** (без RSI):
  - interval 60/300s, W 60/180/360, σ 1.5–3.0, momentum/reversal,
    pz/intz 9 комбинаций, confirm 0/1, direction long/short,
    TP 1.5/3/5%, SL 0.5/0.75%, hold 48 ч, fee 16 bps.
- Кандидаты для OOS: конфиги, выбранные WF на train-фолдах + лучший конфиг
  каждой «семьи» (interval × W × mode × direction) + строгий фильтр.
  Это защищает от отбора только самых переобученных top-net вариантов.
- OOS: до 10 других окон того же режима (оба окна отбора исключены),
  4 дня warm-up, 2 дня хвоста, входы только внутри окна.
- Выходы проверяются по 60s high/low — это главное ограничение скрининга.

## Критерии вердикта

Для long/short берутся только конфиги **по направлению режима**; для
flat/rebound — оба направления (режим не задаёт сторону).

- **A (сильный)**: OOS net > 0, 2026 > 0, ≥60% плюсовых окон, PF ≥ 1.2,
  ≥4 OOS-окон, ≥20 сделок.
- **B (перспективный)**: net > 0, 2026 > 0, ≥50% плюсовых окон, ≥10 сделок.
- **C (слабый)**: net > 0, но не дотягивает до B.
- **—**: net ≤ 0 или нет данных.

## Сводка

| Режим | A | B | C | — |
|---|---:|---:|---:|---:|
| long | 0 твёрдых | 4 | 6 | 20 |
| short | 2 | 5 | 5 | 18 |
| flat | 15 | 10 | 2 | 3 |
| rebound | 8 | 16 | 1 | 5 |

Главный вывод: **flat — самый богатый режим**, rebound — второй,
short — точечный (2 сильных пары), **long — практически пустой**: ни одной
пары, проходящей твёрдый A.

## Твёрдые A (≥4 окон, ≥20 сделок)

### Flat

| Пара | Net % | 2026 | PF | DD | Сделок | Окон + | Конфиг |
|---|---:|---:|---:|---:|---:|---:|---|
| SUI | +27.56 | +7.31 | 1.39 | 12.97 | 89 | 5/8 | 300s/W60/σ2 momentum p1i1 c1 TP5/SL0.75 short |
| OP | +21.62 | +4.32 | 1.51 | 8.56 | 55 | 5/7 | 300s/W60/σ2.5 momentum p1i1 c0 TP5/SL0.75 short |
| ICP | +19.98 | +13.57 | 1.37 | 11.77 | 67 | 3/5 | 300s/W180/σ2 momentum p0i1 c0 TP5/SL0.75 short |
| INJ | +18.67 | +0.49 | 1.67 | 6.42 | 36 | 4/5 | 300s/W360/σ1.5 momentum p0i1 c1 TP5/SL0.75 long |
| **ETH** | +18.03 | +8.54 | 1.73 | 5.35 | 33 | 5/8 | 300s/W180/σ2 momentum p1i0 c0 TP5/SL0.75 long |
| AAVE | +16.68 | +6.79 | 1.50 | 11.77 | 44 | 6/8 | 300s/W60/σ3 reversal p1i1 c0 TP5/SL0.75 long |
| ZEC | +16.42 | +13.24 | 1.30 | 13.10 | 69 | 5/7 | 60s/W60/σ2.5 reversal p1i0 c0 TP5/SL0.75 long |
| BCH | +16.37 | +11.44 | 1.46 | 12.30 | 55 | 7/8 | 300s/W180/σ2.5 reversal p0i1 c1 TP5/SL0.5 short |
| ENA | +13.14 | +6.52 | 1.20 | 15.58 | 98 | 3/5 | 300s/W180/σ2.5 reversal p0i1 c1 TP5/SL0.5 long |
| LINK | +12.84 | +3.96 | 1.52 | 9.50 | 38 | 5/6 | 60s/W180/σ2.5 reversal p1i0 c1 TP5/SL0.5 long |
| ZRO | +11.44 | +8.88 | 1.54 | 5.74 | 33 | 3/5 | 60s/W180/σ2.5 reversal p1i0 c1 TP5/SL0.5 short |
| **BTC** | +11.25 | +5.04 | 1.22 | 10.97 | 68 | 6/10 | 300s/W180/σ1.5 momentum p1i0 c1 TP5/SL0.75 long |
| MNT | +11.10 | +0.58 | 1.97 | 3.28 | 20 | 3/5 | 60s/W60/σ3 momentum p1i0 c0 TP5/SL0.5 long |
| WLD | +9.46 | +1.16 | 1.68 | 5.74 | 22 | 3/4 | 300s/W60/σ3 reversal p1i1 c1 TP5/SL0.5 long |
| XRP | +9.28 | +9.70 | 1.60 | 4.92 | 25 | 3/5 | 60s/W360/σ2.5 reversal p1i0 c0 TP5/SL0.5 short |

### Rebound

| Пара | Net % | 2026 | PF | DD | Сделок | Окон + | Конфиг |
|---|---:|---:|---:|---:|---:|---:|---|
| AVAX | +27.40 | +17.11 | 1.42 | 11.50 | 83 | 6/10 | 300s/W180/σ2.5 momentum p1i1 c1 TP5/SL0.75 short |
| LINK | +15.14 | +4.98 | 1.88 | 5.35 | 24 | 6/7 | 300s/W360/σ3 reversal p1i1 c0 TP5/SL0.75 short |
| BNB | +14.10 | +8.57 | 1.54 | 6.56 | 46 | 5/7 | 300s/W360/σ2 reversal p1i1 c0 TP5/SL0.5 short |
| OP | +13.58 | +7.08 | 1.24 | 9.23 | 70 | 7/10 | 60s/W180/σ2 momentum p1i0 c0 TP5/SL0.75 short |
| LTC | +8.41 | +8.30 | 1.20 | 9.63 | 53 | 6/9 | 60s/W360/σ2 reversal p1i0 c0 TP5/SL0.75 long |
| AAVE | +7.01 | +5.37 | 1.31 | 13.91 | 32 | 6/9 | 300s/W180/σ2 reversal p1i0 c0 TP3/SL0.75 short |
| 1000PEPE | +5.30 | +2.91 | 1.31 | 6.31 | 35 | 4/5 | 60s/W360/σ2.5 momentum p1i0 c1 TP1.5/SL0.75 long |
| ICP | +5.19 | +0.38 | 1.27 | 11.79 | 24 | 4/6 | 300s/W360/σ3 momentum p1i1 c1 TP5/SL0.75 short |

### Short

| Пара | Net % | 2026 | PF | DD | Сделок | Окон + | Конфиг |
|---|---:|---:|---:|---:|---:|---:|---|
| **MNT** | **+44.19** | **+39.97** | 1.40 | 20.67 | 140 | 6/9 | 60s/W60/σ3 reversal p0i1 c1 TP5/SL0.75 short |
| DOGE | +36.68 | +11.68 | 1.46 | 10.33 | 119 | 7/10 | 300s/W180/σ1.5 reversal p1i1 c1 TP3/SL0.75 short |

### Long

Твёрдых A нет. Лучшие B: NEAR +16.56 (2026 +17.24, 3 окна), AVAX +5.28,
INJ +2.80, BCH +1.06. Long-режим по этим данным — самый слабый, как и на
BTC/ETH.

## Вердикты по парам

`A/B/C/—` по режимам long/short/flat/rebound:

| Пара | long | short | flat | rebound |
|---|---|---|---|---|
| 1000PEPE | — | B | B | **A** |
| AAVE | C | — | **A** | **A** |
| ADA | — | — | C | B |
| ARB | C | — | B | B |
| AVAX | B | C | — | **A** |
| BCH | B | — | **A** | B |
| BNB | C | C | C | **A** |
| BTC | — | — | **A** | B |
| DOGE | — | **A** | B | B |
| ENA | C | — | **A** | B |
| ETH | C | C | **A** | B |
| ICP | — | — | **A** | **A** |
| INJ | B | B | **A** | B |
| JUP | — | — | C | B |
| LINK | — | — | **A** | **A** |
| LTC | — | — | B | **A** |
| MNT | A* | **A** | **A** | B |
| NEAR | B | — | B | — |
| ONDO | — | — | B | — |
| OP | C | B | **A** | **A** |
| SOL | — | C | B | B |
| SUI | C | — | **A** | B |
| TAO | C | C | B | B |
| UNI | — | — | B | — |
| WLD | — | — | **A** | B |
| XLM | — | B | B | B |
| XMR | — | B | C | B |
| XRP | C | — | **A** | C |
| ZEC | — | — | **A** | C |
| ZRO | — | — | **A** | C |

`A*` у MNT long — только 3 окна и 24 сделки, в твёрдые A не включён.

## Рекомендации для детального анализа

1. **Приоритет 1 — максимальный счёт (A=1, B=0.5, только твёрдые A):**
   INJ (2.5: flat A + short/long/rebound B), MNT (2.5: short A + flat A +
   rebound B), OP (2.5: flat A + rebound A + short B). Далее ICP, BCH,
   1000PEPE, DOGE, LINK, AAVE (по 2.0).
2. **Flat-фокус:** SUI, BCH, ETH, BTC, ZEC, XRP, ZRO, ENA, WLD, INJ.
3. **Rebound-фокус:** AVAX, BNB, LTC, 1000PEPE, ICP.
4. **Short-фокус:** DOGE и MNT; как B-кандидаты — INJ, OP, XMR, XLM.
5. **Long — низкий приоритет:** устойчивого A нет; максимум B (NEAR, AVAX,
   INJ, BCH). Если long и исследовать, то только NEAR/AVAX.
6. Пары только с B (без твёрдых A): ADA, ONDO, UNI, JUP, NEAR, SOL, TAO —
   во вторую очередь.

## Ограничения скрининга

- 60s-бары: выходы проверяются по минутным high/low, а не по 1s — часть
  внутриминутных стопов/тейков не видна, результаты смещены.
- Нет RSI-фильтра (для ETH/BTC он давал заметный прирост) и нет TP > 5%.
- Сетка урезана (9 216 конфигов против 13–21k в детальных исследованиях).
- Окна OOS для long/short часто короткие (2–4 окна) — статистика слабая.
- Кандидаты отбираются по WF-тесту на окне отбора, OOS — честный, но
  небольшой.
- Данные до 2026-11-15; последние ~2.5 недели 2026 года не учтены.

## Файлы

```
research/multi_pair/
  README.md              # этот отчёт
  common.py              # чтение 60s parquet, сетка, метрики
  build_regimes.py       # разметка ema_20_100_c3 по всем парам
  screen_pair.py         # WF + OOS скрининг одной пары
  summarize.py           # первичная сводка (best any direction)
  analyze.py             # режим-выровненные лучшие варианты + вердикты
  regimes/               # <pair>_periods.csv, <pair>_daily_regimes.csv, regime_stats.csv
  results/               # <pair>.json (сырые результаты)
  summary.csv            # все 120 пар×режим (best any direction)
  summary_aligned.csv    # режим-выровненные лучшие варианты + вердикты
  pair_scores.csv        # счёт пар (A=1, B=0.5)
```

Запуск:

```bash
PYTHONPATH=. python3 research/multi_pair/build_regimes.py
PYTHONPATH=. python3 research/multi_pair/screen_pair.py SOLUSDT
PYTHONPATH=. python3 research/multi_pair/summarize.py
PYTHONPATH=. python3 research/multi_pair/analyze.py
```
