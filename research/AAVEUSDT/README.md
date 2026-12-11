# AAVEUSDT — исследование по режимам `ema_20_100_c3`

Одиннадцатая пара. Итог: **работают только flat и rebound, и оба — на малой
выборке**. Лучший — FA1 (flat long + RSI>50 5m): плюс in-sample и OOS,
2026 +10.3, DD 6.4, серия 6, 19 OOS-сделок. Long и short — нет.

## Данные

- 1s: `/media/sokolovna/D/crypto_data/research_trading_strategy/data/AAVEUSDT/aggregate_1s.csv`
  (вне репозитория, 1.7 GB, **28 095 785** строк, 2024-09-01 .. 2026-12-06).
- Каталог был пуст — файл скачан с нуля за 827 дней, пропущенных дней нет.

## Режимы

`ema_20_100_c3`, 45 периодов, causality 0. График:
`regime_lsfb/price_regimes_ema_20_100_c3.png`.

| Режим | Периодов | Дней | Max длина |
|---|---:|---:|---:|
| long | 8 | 188 | 55 |
| short | 13 | 232 | 35 |
| flat | 13 | 184 | 47 |
| rebound | 11 | 163 | 34 |

## Окна WF

| Режим | Окно | Дней | Ret | Фолды |
|---|---|---|---:|---|
| long primary | 2026-09-20 .. 2026-10-17 | 28 | +10.39% | 2 × 12/6 |
| long alt | 2025-05-17 .. 2025-06-16 | 31 | +23.82% | 2 × 12/6 |
| short primary | 2026-05-20 .. 2026-06-15 | 27 | −16.23% | 2 × 12/6 |
| short alt | 2025-10-29 .. 2025-11-26 | 29 | −18.40% | 2 × 12/6 |
| flat primary | 2026-10-18 .. 2026-11-14 | 28 | −33.80% | 2 × 12/6 |
| flat alt | 2025-01-03 .. 2025-02-18 | 47 | −28.91% | 2 × 20/8 |
| rebound primary | 2026-06-16 .. 2026-07-19 | 34 | +17.96% | 2 × 15/7 |
| rebound alt | 2025-04-20 .. 2025-05-16 | 27 | +63.84% | 2 × 12/6 |

Для long/short-режимов WF прогнан в обе стороны (aligned и counter).

## Walk-forward: strict → OOS

| Режим | Окно | Вход | Strict | OOS в плюсе |
|---|---|---|---:|---:|
| long | primary | long | 1 | 0/1 |
| long | primary | short | 31 (8) | **1/31** |
| long | alt | long | 60 (32) | 0/60 |
| long | alt | short | 138 (71) | 0/60 |
| short | primary | short | 100 (39) | **0/60** |
| short | primary | long | 0 | — |
| short | alt | short | 17 (15) | 0/17 |
| short | alt | long | 4 (1) | 0/4 |
| flat | primary | long | 31 (21) | **2/31** |
| flat | primary | short | 22 (15) | 0/22 |
| flat | alt | long | 0 | — |
| flat | alt | short | 59 (36) | 0/59 |
| rebound | primary | long | 30 (18) | 0/30 |
| rebound | primary | short | 33 (19) | **2/33** |
| rebound | alt | long | 88 (35) | 1/60 (8 сделок) |
| rebound | alt | short | 17 (14) | 1/17 (9 сделок) |

## Варианты

| ID | Режим / вход | Параметры | In-sample | OOS | Сделок | PF | DD | Серия | Окон + | 2026 | Без топ-3 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **FA1** | flat / long | 300s/W180/σ3 rev p0i1 c1 TP5/SL0.75 + RSI>50 5m | **+2.67** | **+12.46** | 19 | 1.97 | 6.42 | **6** | 6/9 | **+10.34** | −1.58 |
| FA2 | flat / long | то же без RSI | −0.54 | +8.55 | 29 | 1.40 | 9.63 | 9 | 6/10 | +7.10 | −5.49 |
| **RA1** | rebound / short | 300s/W60/σ3 rev p0i1 c0 TP3/SL0.5 + RSI>50 5m | −0.79 | +8.32 | 24 | 1.63 | 6.56 | 8 | **5/6** | +5.58 | **+0.28** |
| RA2 | rebound / short | то же, TP4 | −3.29 | **+12.64** | 23 | 1.96 | 6.56 | 8 | 4/6 | +8.58 | +1.60 |

FA1 — единственный конфиг AAVE, где RSI-фильтр улучшает **и** in-sample
(−0.54 → +2.67), **и** OOS (+8.55 → +12.46). У rebound RSI<50/15m и др. хуже;
RSI>50 5m улучшает серию и DD, но in-sample остаётся около нуля (−0.79).

TP-свип (без RSI): flat TP6 +14.55 (2026 +10.10, in-sample +0.99), TP10/12
+21/+24 (2026 +15.6/+16.3), но без топ-3 −7.8 и in-sample минус. Rebound TP4
+12.20 (2026 +10.62, без топ-3 +1.16), TP6 +8.41, TP8 −3.77.

## Отвергнутое

- **long counter-short** (60s/W180/σ3 rev p1i1c1 TP5/SL0.75 short): OOS +7.06,
  все 6 окон в плюсе, но это остриё: TP4 −12.81, TP6 −5.67, без топ-3 −6.98,
  DD 21.9. Не robust.
- **screen-конфиги multi_pair**: flat `300s/W60/σ3 rev` на полном наборе окон
  даёт **−21.18**, rebound `300s/W180/σ2 rev` — **−18.11** (их «плюсы» в
  скрининге не воспроизводятся).
- rebound alt long/short: по 1 плюсовому кандидату на 8–9 сделках — шум.

## Вывод

**AAVEUSDT — только flat (FA1) и rebound (RA1), в демо/малом размере.**
FA1 проходит критерии лучше всех: плюс in-sample, OOS +12.5, 2026 +10.3,
DD 6.4%, серия 6, RSI-фильтр валидирован с двух сторон. Но 19 OOS-сделок,
без топ-3 −1.6 и 6/9 окон — статистики мало. RA1 — 24 сделки, 2026 +5.6,
без топ-3 +0.3, но in-sample ≈ 0.

Для реального счёта я бы ждал ещё несколько flat/rebound-окон.

## Файлы

```
research/AAVEUSDT/
  README.md
  regime_lsfb/ + tools/
  flat/     FA1, FA2 yaml, README, study/, study_alt/, results*/, tp_screen/,
            rsi_tp5/, screen/
  rebound/  RA1, RA2 yaml, README, study/, study_alt/, results*/, tp_screen/,
            rsi_tp3/, screen/
  long/     README, study/, study_alt/, results/, results_counter/, tp_screen/
  short/    README, study/, study_alt/, results*/, results_counter/
```
