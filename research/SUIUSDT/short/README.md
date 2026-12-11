# SUIUSDT — short

Primary-окно: **2025-10-28 .. 2025-12-04** (38 дней, −33.77%), 2 × 15/7.
Alt-окно: **2026-11-11 .. 2026-12-09** (29 дней, −27.03%), 2 × 12/6
(включает докачанные данные).

## Walk-forward

| Окно | Вход | Strict | OOS в плюсе |
|---|---|---:|---:|
| primary | short | 18 (11 с двумя фолдами +) | **0/18** |
| primary | long | 51 (13) | **0/51** |
| alt | short | 37 (21) | **0/37** |
| alt | long | 15 (7) | **0/15** |

Лучшие OOS:
- primary short: −1.75 (`300s/W180/σ2.5 rev p0i1c1 TP4/SL0.625`, 41 сделка) —
  почти ноль, но минус;
- primary counter: −5.31;
- alt short: −5.89;
- alt counter: −3.20.

Ни одного плюсового варианта; лучший болтается около нуля.

Short SUI — не торговать.

## Файлы

```
short/
  study/  study_alt/                    # short WF
  study/wf_counter/  study_alt/wf_counter/
  results/  results_counter/            # strict_top + OOS
```
