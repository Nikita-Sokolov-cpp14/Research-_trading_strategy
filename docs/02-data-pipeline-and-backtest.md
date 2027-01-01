# 02. Данные, PFD-пайплайн и бэктест

## 2.1. Данные

- Источник: 1s-агрегаты Bybit в
  `/media/sokolovna/D/crypto_data/research_trading_strategy/data/<SYMBOL>/aggregate_1s.csv`.
- Рабочие 13 пар: `1000PEPEUSDT`, `ADAUSDT`, `BCHUSDT`, `BTCUSDT`, `DOGEUSDT`,
  `DOTUSDT`, `ETHUSDT`, `JUPUSDT`, `MNTUSDT`, `NEARUSDT`, `OPUSDT`, `XRPUSDT`,
  `ZROUSDT`.
- Актуальность: данные обновлены до **2026-12-30 23:59 UTC** (continuation/medium-candle/RSI-исследования выполнены на данных до 2026-12-24, live-сверка новой версии — до 2026-12-30); исторические live-сводки в `modeling/all_pairs_select` зафиксированы на данных до 2026-12-19.
- Формат: `.csv` может быть TSV (`\t`), `;` или `,`; загрузчик
  `pfd_optimizer.data_loader.load_aggregated_1s` определяет разделитель.
  Обязательные 9 колонок: `ts`, `open`, `high`, `low`, `close`, `buy_vol`,
  `sell_vol`, `trade_count`, `vwap`. `ts` — UTC миллисекунды, сортировка по
  `ts`, дубликаты `ts` — остаётся последний.
- Основной оптимизатор/лоадер не загружает `open` и `trade_count` (экономия
  памяти). Для свечных исследований (medium-candle) `open` читается отдельным
  потоковым загрузчиком.
- Данные в git не входят. Для новой пары создают симлинк
  `data/<SYMBOL>` → внешняя папка, запускают загрузчик, затем симлинк удаляют.
- Скрипты:
  - `data/download_aggregate_1s.py SYMBOL DD.MM.YYYY DD.MM.YYYY` — загрузка
    дневных архивов Bybit (нужна сеть; проверяет символ через Bybit API);
    `--append` — дозагрузка;
  - `data/aggregate_1s.py --input ... --output ...` — агрегация публичных
    трейдов в 1s-бары (наследуемые дефолты путей не использовать, передавать
    явно).

## 2.2. Причинное выравнивание времени

Во всех свежих исследованиях используется правило:

```text
D = ((signal_ts // interval_ms) + 1) * interval_ms   // конец бакета сигнала
q = ((D // tf_ms) - 1) * tf_ms                       // последний закрытый бар TФ
```

Бар с ключом `q` закрывается в `q + tf_ms <= D` и только такие данные
доступны для фильтра. Подробно, с примерами и индикаторами —
[`06-causal-alignment.md`](06-causal-alignment.md) и
[`modeling/continuation_filter/integration/CPP_SPEC.md`](../modeling/continuation_filter/integration/CPP_SPEC.md).

## 2.3. Основной пайплайн PFD

Последовательность в `pfd_optimizer` / `research/coverage/generate_portfolio.py`:

1. **Агрегация интервалов** — `aggregate_intervals(df, interval_sec)`:
   бакеты `(ts // interval_ms) * interval_ms`; в каждом:
   `buy_vol_acc`, `sell_vol_acc`, `high_max`, `low_min`, `close_last`,
   `vwap_last`, `close_last_ts` (последний ts внутри бакета), `count_sec`;
   `flow = (buy - sell) / (buy + sell)`.
2. **PFD-компоненты** — `compute_pfd_components(dint, window_size, price_source, max_gap_sec)`:
   считаются `pz`, `intz` и др. по ценам/потоку; `price_source` в исследованиях
   обычно `vwap`.
3. **Режимные/объёмные признаки** — `compute_regime_features(...)`:
   `autocorr`, `vol_ratio`, `vol24`, `vol1h`, `volspike`; в конфигах 19 портфеля
   эти дополнительные фильтры обычно выключены (`autocorr_window=0`,
   `vol_window=0`, пороги `vol24Max=0` и т.д.), но поля должны быть.
4. **Сигнал** — `compute_signals_from_components(...)`:
   - `sigma` — порог `comb` (`>= sigma` → Buy, `<= -sigma` → Sell);
   - `signal_mode`: `reversal` инвертирует Buy/Sell, `momentum` — нет;
   - `direction`: `long`/`short` — разрешённое направление входа;
   - `confirm_intervals`: подтверждение сигнала N предыдущими интервалами;
   - `pz_weight`, `intz_weight`: веса компонент (в самом `comp["comb"]`
     хранится только `pz - intz`, веса применяются при расчёте сигнала);
   - `trend_ema_span=0`, `trend_filter_mode="aligned"` в основном портфеле;
   - `vol_ratio`/`vol24`/`vol1h`/`volspike` передаются, но обычно отключены.
5. **Гейты на сигнал** (в `generate_portfolio.py` и `symbols/*.ini`):
   - **built-in RSI** (`rsiEnabled=1`): allow-условие, сигнал сохраняется только
     если `RSI14(timeframeMs)` сравнимо с порогом 50 (`<` или `>` по конфигу);
     RSI считается по закрытым барам выбранного ТФ;
   - **`regimeGate`**: сигнал обнуляется вне периодов своего дневного режима
     (`flat/short/long/rebound`) **до** бэктеста; вне режима конфиг не входит и
     не блокирует входы;
   - **`extraRsi`** (если включён): block-условие соответствующего направления
     (`long`/`short`) при `RSI14(timeframeMs) >/< threshold`.
6. **Исполнение и бэктест**:
   - сигнал появляется на закрытии интервала; в research цена входа —
     `close_last` последнего 1s-бара интервала, `entry_ts = close_last_ts`;
   - одна позиция на конфиг; сигналы во время позиции игнорируются;
     противоположный сигнал не закрывает позицию;
   - TP/SL проверяются на 1s-барах **строго после** секунды входа; цена выхода
     ровно по порогу; при касании TP и SL в одном 1s-баре при
     `conservative_intrabar=true` побеждает SL;
   - `max_hold_sec` (обычно 172800 = 48 ч); `max_gap_sec` (обычно 3600) режет
     сегменты и принудительно закрывает позицию по `gap` на последнем close
     перед разрывом;
   - комиссия: `side * (exit/entry - 1) - 2 * fee_bps / 1e4` в процентах;
     fee не меняется при фильтрации.

## 2.4. Дневные режимы `ema_20_100_c3`

Каждый конфиг работает только в своём режиме дневного классификатора:

- дневные OHLC строятся из 1s (`build_daily.py` в
  `research/<SYM>/regime_lsfb/`);
- признаки/правила режимов — `research/<SYM>/regime_lsfb/regime_lib.py`,
  запуск `run_regime.py` (для BTC — отдельные скрипты в
  `research/BTCUSDT/out/regime_lsfb/`);
- результат: `regime_periods_ema_20_100_c3.csv` с колонками
  `regime,start,end,...`, а также `daily_regimes_ema_20_100_c3.csv`,
  `regime_summary.csv`;
- периоды в `regime_periods`: даты `start..end` включительно; в коде
  `regime_intervals()` переводит `end` в конец дня (UTC 23:59:59.999);
- в `generate_portfolio.py` и `prepare.py` используется `mask_ts(ts, intervals)`;
  конфиг не может войти/заблокировать вход вне своего режима.

## 2.5. Метрики и walk-forward

`pfd_optimizer.metrics` / `walk_forward.optimize`:

- `net_pnl_pct` — **сумма** процентных доходностей сделок, не компаундинг;
- `sharpe_trades` — `mean/std(ddof=1) * sqrt(N)` по сделкам, не annualized;
- `max_drawdown_pct` — по кривой суммы PnL, старт с 0;
- риск-фильтры (`min_trades`, `min_win_rate`, `min_profit_factor`,
  `max_drawdown_pct`, `min_expectancy_pct`) ограничивают **train**;
  `min_total_trades` фильтрует только test-таблицы;
- поддерживаемые objective — только `OBJECTIVE_ALIASES` в `metrics.py` плюс
  `low_losing_streak`; неизвестные имена (включая `composite`) молча падают в
  `sharpe_trades`;
- walk-forward блоки — UTC-календарные дни от дня первого `ts`
  (`ts // 86_400_000`), а не «дни с данными»; на гэпах возможны пустые блоки;
- кэширование в `optimize`: PFD-компоненты по
  `(interval_sec, window_size, price_source)`, режимные фичи по
  `(autocorr_window, vol_window, price_source)` — при правках цикла сохранять
  группировку.

## 2.6. Модели исполнения

### Market-only (базовая)

`pfd_optimizer.backtest.run_backtest` / `modeling/BTCUSDT/limit_model.simulate_market`:
вход и выход по рынку, цена входа — `close_last` интервала, выход по 1s
high/low (TP/SL), timeout/gap — по close; fee 16 bps/сторона.

### Limit + market (принятая live-политика)

`simulate_limit` (см. `modeling/BTCUSDT/limit_model.py`):

1. сигнал → лимит на `entry_px ∓ N * tick` (long ниже цены, short выше);
2. ждём `T` секунд; если 1s low/high коснулся лимита — вход по лимиту
   (fee 6.4 bps); если нет — market по последнему 1s close в окне (fee 16 bps);
3. TP: при касании TP выставляется лимит по цене TP и ждётся `T` секунд;
   исполнение — 6.4 bps; иначе market по close (16 bps);
4. SL / timeout / gap — только market (16 bps).

Принято: **N=5, T=5 c** для дорогих/крупнотиковых пар **BTC, BCH, ETH, NEAR,
DOT**; остальные 8 пар — market-only. Модель оптимистична: исполнение лимита
по касанию 1s high/low без очереди, частичных исполнений и задержки отправки.

## 2.7. Ограничения и известные особенности

- `comp["comb"]` в `compute_pfd_components` — только `pz - intz`; веса
  `pzWeight`/`intzWeight` применяются позже в `compute_signals_from_components`.
  Не читать `comp["comb"]` при весах ≠ 1.
- `vol24_*`/`vol1h_*` окна и `min_periods` из спецификации не настраиваются;
  код оценивает число баров по медианному шагу и берёт
  `min_periods = max(2, bars // 4)`.
- `autocorr_window`/`vol_window` 1–2 пропускаются в `compute_regime_features`,
  но падают с `ValueError` в `compute_signals_from_components`; ставить 0 или ≥3.
- `trend_ema_span=1` молча отключает trend-фильтр.
- Legacy-хелперы (`PFDConfig`, `compute_pfd_signals`, `backtest_on_intervals`,
  `run_backtest_trailing`, `utils.attach_close_last_ts`) — обёртки/эксперименты,
  не основной путь `optimize()`.
- Комиссии и проскальзывание live отличаются от research (в live-сверке
  фактическая комиссия ~9.96 bps/сторона, задержка входа 1–3 с и т.п.); см.
  [`results/live_reconciliation_2026-12-14_20.md`](../results/live_reconciliation_2026-12-14_20.md).
