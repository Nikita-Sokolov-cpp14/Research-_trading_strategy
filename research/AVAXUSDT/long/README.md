# AVAXUSDT — long

Primary-окно: **2025-09-10 .. 2025-10-06** (27 дней, +3.84%), 2 × 12/6.
Alt-окно: **2024-11-12 .. 2024-12-20** (39 дней, +17.22%), 2 × 15/7.

## Walk-forward

| Окно | Вход | Strict | OOS в плюсе |
|---|---|---:|---:|
| primary | long | 100 (35 с двумя фолдами +) | **0/60** |
| primary | short | 94 (9) | **0/55** |
| alt | long | 77 (51) | **0/60** |
| alt | short | 22 (6) | 0/22 |

Лучшие OOS:
- primary long: −16.35 (`300s/W60/σ3 rev p1i1c0 TP4/SL0.375`, 55 сделок);
- primary counter: −1.67 (6 сделок) — фактически пусто;
- alt long: −39.69; alt counter: −26.14.

Long AVAX — не торговать, ни в одну сторону.

## Файлы

```
long/
  study/  study_alt/                # long WF
  study/wf_counter/  study_alt/wf_counter/
  results/  results_counter/        # strict_top + OOS
```
