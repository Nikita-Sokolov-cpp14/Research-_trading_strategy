# Реестр пар (статусы)

Обновлено: 2026-12-11. Статусы — по итогам исследования каждого режима
(`ema_20_100_c3`), WF и OOS на чужих окнах. «Нет» = торговать не рекомендуется,
пара отложена до отдельного разбора (в т.ч. с более плавными режимами).

## Неторгуемые

| Пара | Причина | Где смотреть |
|---|---|---|
| ICPUSDT | только слабый flat, остальное минус | `research/ICPUSDT/README.md` |
| INJUSDT | отклонена ранее | `research/INJUSDT/README.md` |
| LINKUSDT | нет in-sample эджа, только OOS-подбор | `research/LINKUSDT/README.md` |
| SOLUSDT | WF-семьи не выжили; OOS только подбор | `research/SOLUSDT/README.md` |
| AVAXUSDT | rebound short PF 1.04, DD 40 | `research/AVAXUSDT/README.md` |
| SUIUSDT | counter-short убыточен in-sample; flat PF 1.03 | `research/SUIUSDT/README.md` |
| UNIUSDT | flat short с 2026 минусом; остальное 0 | `research/UNIUSDT/README.md` |
| ENAUSDT | единственная семья — OOS-подбор | `research/ENAUSDT/README.md` |
| WLDUSDT | плюсы только на fold/OOS, in-sample минус | `research/WLDUSDT/README.md` |
| **HYPEUSDT** | **решение 11.12.2026**: rebound short не торгуем (серия 19–21, DD 20–25, без топ-3 минус, короткая история) | `research/HYPEUSDT/README.md` |
| **TAOUSDT** | **решение 11.12.2026**: short с 2026 +0.4 и серией 18; прибыль из одного окна | `research/TAOUSDT/README.md` |
| **ONDOUSDT** | rebound short: 16 OOS-сделок, без топ-3 −3.66, всё в 2–3 сделках | `research/ONDOUSDT/README.md` |

## Условно / демо (малый размер)

| Пара | Рабочий режим | Лучший вариант | Где смотреть |
|---|---|---|---|
| AAVEUSDT | flat / rebound | FA1 (flat long + RSI>50 5m) | `research/AAVEUSDT/README.md` |
| ADAUSDT | flat / long-counter | AD1 (flat long TP12) | `research/ADAUSDT/README.md` |
| DOTUSDT | long | DL1 (long momentum TP6) | `research/DOTUSDT/README.md` |
| NEARUSDT | flat | NL1 (flat short TP6) | `research/NEARUSDT/README.md` |

## Рабочие

| Пара | Рабочий режим | Лучший вариант | Где смотреть |
|---|---|---|---|
| BCHUSDT | flat | FB1 (short reversal + RSI<50 5m) | `research/BCHUSDT/README.md` |
| XRPUSDT | long (counter-short) | XC1 (short в long-режиме, TP4) | `research/XRPUSDT/README.md` |
| ZROUSDT | long (ZL1/ZL2) + short-alt (ZS1/ZS2) | ZL2 (long TP10), ZS1 (short TP2) | `research/ZROUSDT/README.md` |
| JUPUSDT | rebound (RJ1/RJ2) + short counter-long (SC1/SC2) | RJ2 (rebound short TP6 + RSI>50), SC2 (counter-long TP6) | `research/JUPUSDT/README.md` |

JUP: rebound-семья плюсовая в 6–7 из 13 окон; counter-long — контр-тренд,
DD 15–20%, серия 14. Малый/средний размер.

## Ранее исследованы (вне текущего цикла)

BTCUSDT, ETHUSDT, MNTUSDT, OPUSDT, DOGEUSDT, 1000PEPEUSDT — рабочие конфиги
описаны в их README; статус для текущего портфеля здесь не фиксируется.
Для 1000PEPE в текущем портфеле используется **F1** (flat, RSI>50 15m).
