# 04. Конфигурации: 13 пар / 19 конфигов

Источник истины по параметрам: `research/coverage/generate_portfolio.py`
(`CONFIGS`) и `symbols/<SYM>.ini`. Ниже — сводка на текущее состояние.

Обозначения:
- `interval` — интервал сигнала PFD, секунды; `W` — `windowSize`;
- `σ` — `sigma`; `pz/intz` — веса; `conf` — `confirmIntervals`;
- `TP / SL` — доли (`0.03` = 3%, `0.0075` = 0.75%);
- `weight` — вес в портфеле;
- **built-in RSI** — allow-условие из `[RSI]`: сигнал допускается, только если
  `RSI14(T) < 50` или `> 50`;
- **extraRsi** — block-условие из секции PFD: подавляет вход указанного
  направления, если условие истинно;
- `regime` — дневной режим `ema_20_100_c3`, в котором работает конфиг.

## 4.1. Все 19 конфигов

| Пара | Конфиг | Режим | Напр. | interval | W | σ | mode | pz/intz | conf | TP / SL | Вес | Существующие RSI-фильтры |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---|
| 1000PEPEUSDT | PEPE_F1 | flat | short | 300 | 60 | 2.0 | reversal | 0/1 | 0 | 0.06 / 0.0075 | 1.0 | built-in RSI>50 15m; `[RSI] enabled=1` |
| BTCUSDT | BTC_F1t3 | flat | long | 300 | 360 | 2.0 | momentum | 0/1 | 0 | 0.03 / 0.0075 | 1.0 | extraRsi 30m RSI<35 block long |
| BTCUSDT | BTC_S1 | short | short | 300 | 60 | 2.0 | momentum | 1/1 | 1 | 0.03 / 0.0075 | 1.0 | built-in RSI<50 15m |
| DOGEUSDT | DOGE_R1 | rebound | long | 300 | 60 | 2.0 | momentum | 1/0 | 0 | 0.03 / 0.0075 | 1.0 | нет |
| DOGEUSDT | DOGE_S1 | short | short | 300 | 180 | 1.5 | reversal | 1/1 | 1 | 0.08 / 0.0075 | 1.0 | extraRsi 4h RSI>70 block short |
| ETHUSDT | ETH_V5 | short | short | 60 | 180 | 3.0 | reversal | 0/1 | 1 | 0.07 / 0.005 | 1.0 | built-in RSI<50 15m |
| MNTUSDT | MNT_FL1 | flat | long | 60 | 60 | 3.0 | momentum | 1/1 | 0 | 0.03 / 0.0075 | 1.0 | built-in RSI>50 5m; extraRsi 1d RSI<40 block long |
| MNTUSDT | MNT_RB3 | rebound | long | 60 | 60 | 3.0 | momentum | 1/0 | 1 | 0.02 / 0.00625 | 1.0 | built-in RSI>50 5m |
| OPUSDT | OP_FS1 | flat | short | 300 | 60 | 2.5 | momentum | 1/1 | 0 | 0.04 / 0.0075 | 1.0 | нет |
| OPUSDT | OP_RS1 | rebound | short | 60 | 180 | 2.0 | momentum | 1/0 | 0 | 0.06 / 0.0075 | 1.0 | нет |
| BCHUSDT | BCH_FB1 | flat | short | 300 | 360 | 2.0 | reversal | 0/1 | 1 | 0.05 / 0.0075 | 1.0 | built-in RSI<50 5m |
| ZROUSDT | ZRO_ZL2 | long | long | 300 | 60 | 2.0 | reversal | 1/0 | 1 | 0.10 / 0.00625 | 1.0 | нет |
| ZROUSDT | ZRO_ZS1 | short | short | 300 | 180 | 3.0 | reversal | 1/0 | 0 | 0.02 / 0.005 | 1.0 | нет |
| XRPUSDT | XRP_XC4 | long | short | 60 | 180 | 2.5 | momentum | 0/1 | 1 | 0.08 / 0.0075 | 1.0 | extraRsi 8h RSI>70 block short |
| JUPUSDT | JUP_RJ2 | rebound | short | 60 | 360 | 3.0 | reversal | 1/1 | 1 | 0.06 / 0.0075 | 1.0 | built-in RSI>50 5m |
| JUPUSDT | JUP_SC2 | short | long | 300 | 60 | 3.0 | reversal | 0/1 | 1 | 0.06 / 0.0075 | 1.0 | extraRsi 1h RSI<40 block long |
| ADAUSDT | ADA_AD1 | flat | long | 300 | 360 | 1.5 | momentum | 1/0 | 1 | 0.12 / 0.0075 | 0.5 | нет |
| DOTUSDT | DOT_DL1 | long | long | 60 | 360 | 3.0 | momentum | 0/1 | 1 | 0.06 / 0.0075 | 0.5 | нет |
| NEARUSDT | NEAR_NL1 | flat | short | 300 | 60 | 2.0 | reversal | 0/1 | 0 | 0.06 / 0.0075 | 0.5 | нет |

Примечания:
- Все RSI — RSI14 Wilder. Встроенный `[RSI]` — **allow** (условие должно
  выполниться), `extraRsi` — **block** (условие подавляет вход).
- У всех конфигов `trendMode=aligned`, `trendEmaSpan=0`, `trendStrengthMin=0`,
  `volWindow=0`, `vol24Max=0`; в `generate_portfolio` используются
  `autocorr_window=0`, `vol_window=0`, `max_gap_sec=3600`, `max_hold=172800`.
- В C++/live часть конфигов имеет также `price_source`/PFD-реализацию в самом
  C++ проекте; в research-пайплайне для PFD/trend используется `vwap`
  (`price_source="vwap"`), а цена входа/выхода — `close_last`/1s close.

## 4.2. Роли пар и ссылки на исследования

По `research/PAIRS.md` (обновлён 11.12.2026) и текущему портфелю:

| Пара | Рабочий режим / конфиги | Статус / комментарий | Где смотреть |
|---|---|---|---|
| BTCUSDT | flat BTC_F1t3, short BTC_S1 | базовые конфиги, limit N5/T5; BTC_F1t3 с extraRsi 30m RSI<35 | `research/BTCUSDT/README.md`, `WORKING_CONFIGS.md` |
| ETHUSDT | short ETH_V5 | limit N5/T5 | `research/ETHUSDT/README.md` |
| BCHUSDT | flat BCH_FB1 | limit N5/T5; built-in RSI<50 5m | `research/BCHUSDT/README.md` |
| DOGEUSDT | rebound DOGE_R1, short DOGE_S1 | market-only | `research/DOGEUSDT/README.md` |
| 1000PEPEUSDT | flat PEPE_F1 | выбран F1 вместо F3 (см. `pepe_f1_vs_f3.md`) | `research/1000PEPEUSDT/README.md` |
| XRPUSDT | long XRP_XC4 (counter-short) | market-only; extraRsi 8h RSI>70 | `research/XRPUSDT/README.md` |
| JUPUSDT | rebound JUP_RJ2, short counter-long JUP_SC2 | market-only; RJ2 RSI>50 5m, SC2 extraRsi 1h RSI<40 | `research/JUPUSDT/README.md`, `modeling/JUPUSDT/README.md` |
| MNTUSDT | flat MNT_FL1, rebound MNT_RB3 | market-only; FL1 RSI>50 5m + extraRsi 1d RSI<40 | `research/MNTUSDT/README.md` |
| OPUSDT | flat OP_FS1, rebound OP_RS1 | market-only | `research/OPUSDT/README.md` |
| ADAUSDT | flat ADA_AD1 | вес 0.5, market-only | `research/ADAUSDT/README.md` |
| DOTUSDT | long DOT_DL1 | вес 0.5, limit N5/T5 | `research/DOTUSDT/README.md` |
| NEARUSDT | flat NEAR_NL1 | вес 0.5, limit N5/T5 | `research/NEARUSDT/README.md` |
| ZROUSDT | long ZRO_ZL2, short ZRO_ZS1 | market-only | `research/ZROUSDT/README.md` |

Исследованы и **не включены в портфель** (см. `research/PAIRS.md`):
AAVEUSDT (условно/демо), AVAXUSDT, ENAUSDT, HYPEUSDT, ICPUSDT, INJUSDT,
LINKUSDT, ONDOUSDT, SOLUSDT, SUIUSDT, TAOUSDT, UNIUSDT, WLDUSDT.
Каждое решение и причины — в `research/<SYM>/README.md`.

## 4.3. Изменение конфигов

- Правка `symbols/*.ini` — ручное решение; исследования и папки
  `modeling/continuation_filter` автоматически ничего в live не меняют.
- При добавлении нового фильтра в C++:
  1. зафиксировать точное причинное правило (`docs/06-causal-alignment.md`);
  2. проверить полный бэктест и (для limit-пар) limit-модель N5/T5;
  3. проверить OOS/эпизодную устойчивость, плато параметров, TP/DD/серию;
  4. обновить `.ini`, `existing_configs.csv` и документацию;
  5. отдельно пересчитать `modeling/all_pairs_select` и сверить live.
