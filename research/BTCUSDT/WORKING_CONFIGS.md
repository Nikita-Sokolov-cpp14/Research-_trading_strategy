# BTCUSDT — рабочие конфигурации

Формат: `режим — название — путь к конфигурации`.

- `short` — `S1_rsi15` — `research/BTCUSDT/S1_rsi15_params.yaml`
- `flat (long)` — `F1t3` — `research/BTCUSDT/flat/selected/F1t3_long_mom_300s_w360_s2_tp3_sl0.75.yaml`

| Режим | Название | Параметры | OOS | PF | MaxDD % | Серия | Путь |
|---|---|---|---:|---:|---:|---:|---|
| short | **S1_rsi15** | 300s/W60/σ2 momentum p1i1 c1 TP3/SL0.75 + RSI<50 15m | +13.23 (43) | 1.48 | 6.95 | 5 | `S1_rsi15_params.yaml` |
| flat / long | **F1t3** | 300s/W360/σ2 momentum p0i1 c0 TP3/SL0.75 | +16.13 (46) | 1.59 | 4.28 | 4 | `flat/selected/F1t3_long_mom_300s_w360_s2_tp3_sl0.75.yaml` |

Метрики: S1_rsi15 — 9 чужих short-окон (99 дней), fee 16 bps; F1t3 — 14
flat-окон (264 дня), 2024 −2.14 / 2025 +13.89 / 2026 +4.39.

Обе конфигурации — `direction`-специфичные (short и long), между собой не
коррелируют (дневная корреляция PnL ≈ 0.00). С ETH V5_2026_rsi50_15m связь
слабая: дневная 0.10 (S1 vs ETH 0.12, в 2026 0.24), одновременных входов нет.
Подробности — `research/correlation/README.md`.
