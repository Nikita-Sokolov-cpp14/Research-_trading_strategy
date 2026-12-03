# ETHUSDT — rebound-режим: walk-forward и тест

Исследование rebound-режима ETHUSDT по той же методике, что short/long/flat:
walk-forward на длинном окне, отбор, проверка на других rebound-окнах (оба
направления), RSI.

## 1. Окно

В разметке `ema_20_100_c3` в июле–августе 2026 одно rebound-окно:

- **2026-07-05 .. 2026-08-12**, 39 дней, 1785.02 → 1878.81 (**+5.25%**),
  просадка внутри −5.62%, раскачка +12.13%.
- 2 215 897 строк 1s в точном окне (2 479 645 с warm-up).

Walk-forward: rolling, `n_folds=2`, **train 20 / test 8** (20 + 16 = 36 ≤ 39).
Тестовое покрытие — 16 из 39 дней.

| Фолд | Train | Test |
|---|---|---|
| 1 | 2026-07-05 .. 07-24 | 2026-07-25 .. 08-01 |
| 2 | 2026-07-13 .. 08-01 | 2026-08-02 .. 08-09 |

## 2. Важное ограничение

**Это последнее rebound-окно в данных ETH:** после 2026-08-12 и до конца
файла (2026-11-30) режим rebound больше не встречается. Поэтому OOS — это
**9 более ранних rebound-окон (131 день)**, а не более свежих.

- Тест «назад» слабее теста «вперёд»: окна OOS предшествуют окну отбора,
  уровни цены там другие (1768…3167 против 1785…1879).
- Проверить, работает ли конфиг на новых rebound-данных, сейчас невозможно —
  это можно будет сделать только после появления следующего rebound-периода
  в обновлённых данных.

## 3. Методика

- Сетка: **13 440 конфигураций на направление** (384 signal × 35 exit),
  TP 0.75–5%, SL 0.25–0.75%, hold 48 ч, fee 16 bps.
- Прогнаны оба направления: `long` и `short`.
- OOS: **9 других rebound-окон ETH (131 день)**; их суммарная доходность
  смешанная (от −12.6% до +39.9% по цене).
- Отбор: `TP/SL >= 3`, ≥8 тестовых сделок, pooled test net > 0, серия ≤3,
  PF ≥1.2; ослабленный набор — ≥6 сделок, серия ≤5.

## 4. Отбор

| Направление | net>0, ≥6 сделок | строгих | оба фолда + | ослабленных |
|---|---:|---:|---:|---:|
| long | 335 | 27 | 16 | 109 |
| short | 391 | 77 | 0 | 199 |

## 5. OOS на других rebound-окнах

| Направление | Набор | Кандидатов | Плюсовых OOS | Лучший OOS |
|---|---:|---:|---:|---:|
| long | строгий | 27 | **0** | −13.36% |
| long | ослабленный | 109 | **0** | −1.44% |
| short | строгий | 77 | **2** | +0.56% |
| short | ослабленный | 199 | **3** | +0.58% |

Медианный кандидат глубоко в минусе (long −87%, short −23…−27%). Лучшие
short-варианты дают **около нуля**, long — стабильно отрицательны.

## 6. Зафиксированные варианты (экспериментальные)

Файлы созданы для полноты картины, но **торговать их не рекомендуется**:
PF ≈ 1.0, P(loss) ≈ 46–49%, прибыль исчезает при удалении топ-3 сделок.

| ID | dir | interval | W | σ | mode | pz/intz | confirm | TP | SL | RSI | WF-тест | OOS |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| RB1 | short | 60 | 180 | 3.0 | reversal | 0 / 1 | 0 | 4.0% | 0.75% | — | +2.55 (8) | +0.56 |
| RB2 | short | 60 | 180 | 3.0 | reversal | 0 / 1 | 0 | 3.0% | 0.75% | — | +1.50 (9) | +0.40 |
| RB3_rsi50_15m | long | 300 | 60 | 2.0 | reversal | 0 / 1 | 1 | 3.0% | 0.75% | >50 15m | +2.16 (9) | +2.24 |

| ID | Сделок | Net % | Gross @0 | PF | MaxDD % | Серия | Плюсовых окон | 2025 | 2026 | Без топ-3 | P(loss) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RB1 | 48 | +0.56 | +15.92 | 1.01 | 17.72 | 11 | 4 / 9 | +4.49 | −3.93 | −10.48 | 48.5% |
| RB2 | 50 | +0.40 | +16.40 | 1.01 | 18.72 | 11 | 5 / 9 | +8.60 | −8.20 | −7.64 | 48.2% |
| RB3_rsi50_15m | 76 | +2.24 | +26.56 | 1.04 | 10.88 | 7 | 4 / 9 | +8.62 | −6.38 | −5.80 | 45.8% |

### PnL по окнам (net %)

| rebound-окно | Дней | Ret % | RB1 | RB2 | RB3_rsi50_15m |
|---|---:|---:|---:|---:|---:|
| 2025-02-12..02-18 | 7 | −2.44 | −1.07 | +2.68 | −2.14 |
| 2025-03-25..04-05 | 12 | −12.60 | +0.47 | +2.15 | −1.60 |
| 2025-04-24..05-17 | 24 | +39.89 | −2.74 | −3.74 | +5.37 |
| 2025-11-29..12-21 | 23 | +0.43 | **+7.83** | **+7.51** | **+6.99** |
| 2026-01-07..01-24 | 18 | −6.80 | −1.67 | −2.67 | −8.74 |
| 2026-02-23..03-01 | 7 | +4.50 | −0.60 | −1.60 | +6.97 |
| 2026-03-13..03-28 | 16 | −4.66 | −6.42 | −6.42 | +0.55 |
| 2026-04-14..04-30 | 17 | −2.78 | +0.61 | +0.34 | −2.48 |
| 2026-06-16..06-22 | 7 | −3.63 | +4.15 | +2.15 | −2.67 |
| **2026-07-05..08-12** (отбор) | 39 | +5.25 | — | — | — |

## 7. RSI-фильтр

- **Short reversal (RB1/RB2): RSI не помогает.** `RSI>50 5m` даёт RB1 +1.31
  (28 сделок), `RSI<50` уводит в минус (−5.1…−5.6). Всё в пределах шума.
- **Long reversal (RB3): `RSI>50 15m` вытягивает базу** с −13.36 до +2.24
  (DD 19.84 → 10.88, P(loss) 80% → 46%), но результат всё равно на грани нуля.

## 8. Вывод

1. **Устойчивого rebound-варианта для ETH нет.** Ни один кандидат не даёт
   внятного OOS: long 0 из 27 строгих, short 2 из 77 (и те +0.4…+0.6%).
2. **Gross положительный, но комиссии всё съедают.** При 0 bps RB1 +15.92,
   RB2 +16.40, RB3 +26.56; при 16 bps остаётся +0.4…+2.2. То есть семейство
   ловит движение, но слишком часто и слишком мелко для 32 bps round-trip.
3. **2026 у всех в минусе** (RB1 −3.93, RB2 −8.20, RB3 −6.38), а именно на
   2026 приходится окно отбора — переноса на более поздние rebound-окна нет.
4. **Ограничение данных:** после 2026-08-12 rebound в ETH не встречается,
   поэтому честный forward-тест невозможен. Все OOS-окна — более ранние.
5. Практический вывод: rebound ETH при 16 bps **пропускаем**. Если появятся
   данные с новым rebound-периодом, стоит перепроверить RB3 (long + RSI>50
   15m) и RB2 — они хотя бы gross-положительны и имеют 4–5 плюсовых окон.
   При комиссии 2–5 bps RB3 дал бы +18…+23% — это единственная причина
   держать вариант в поле зрения.

## 9. Файлы и запуск

```
research/ETHUSDT/rebound/
  README.md                  # этот отчёт
  RB1.yaml                   # short reversal 60s/W180 (экспериментальный)
  RB2.yaml                   # short reversal 60s/W180, TP3 (экспериментальный)
  RB3_rsi50_15m.yaml         # long reversal 300s/W60 + RSI>50 15m
  study/
    core_long.yaml           # сетка, direction=long, 20/8, 2 фолда
    core_short.yaml          # сетка, direction=short, 20/8, 2 фолда
    extract_windows.py       # rebound-окна (+4 дня warm-up) в /tmp/opencode/rebound_windows
    extract_target.py        # точное окно 2026-07-05..08-12
    pooled_test.py
    select_candidates.py
    validate_variants.py     # OOS по окнам, аргумент направления
    validate_rsi_generic.py
    wf_long/, wf_short/      # вывод optimize()
    results_long/, results_short/  # candidates, per_window, aggregate, trades
    rsi/                     # RSI-прогон выбранных вариантов
```

```bash
PYTHONPATH=. python3 research/ETHUSDT/rebound/study/extract_windows.py rebound
PYTHONPATH=. python3 research/ETHUSDT/rebound/study/extract_target.py 2026-07-05 2026-08-12

for d in long short; do
  PYTHONPATH=. python3 -c "
from pfd_optimizer.walk_forward import optimize
optimize('research/ETHUSDT/rebound/study/core_$d.yaml',
         '/tmp/opencode/rebound_windows/target_20260705_20260812.csv',
         'research/ETHUSDT/rebound/study/wf_$d')"
  PYTHONPATH=. python3 research/ETHUSDT/rebound/study/pooled_test.py research/ETHUSDT/rebound/study/wf_$d
  PYTHONPATH=. python3 research/ETHUSDT/rebound/study/select_candidates.py \
      research/ETHUSDT/rebound/study/wf_$d research/ETHUSDT/rebound/study/results_$d
done

PYTHONPATH=. python3 research/ETHUSDT/rebound/study/validate_variants.py candidates_relaxed \
    research/ETHUSDT/rebound/study/results_short rebound_20260705_20260812 /tmp/opencode/rebound_windows short
PYTHONPATH=. python3 research/ETHUSDT/rebound/study/validate_rsi_generic.py \
    research/ETHUSDT/rebound/study/rsi/variants.csv research/ETHUSDT/rebound/study/rsi \
    rebound_20260705_20260812 /tmp/opencode/rebound_windows
```
