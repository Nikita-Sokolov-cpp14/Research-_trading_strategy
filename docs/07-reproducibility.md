# 07. Воспроизводимость: окружение, команды, результаты

## 7.1. Окружение

- Python **3.12**.
- Зависимости: `numpy`, `pandas`, `tqdm`, `pyyaml`; для части
  исследовательских скриптов (фильтры/event study) — `scipy`.
  Готового `requirements.txt`/`pyproject.toml`/виртуального окружения в
  репозитории нет.
- Автотестов, линтера и CI нет. Проверка изменений — smoke-run на небольшом
  срезе данных.

```bash
pip install numpy pandas tqdm pyyaml scipy
```

## 7.2. Данные

Основные 1s-данные лежат вне репозитория:

```text
/media/sokolovna/D/crypto_data/research_trading_strategy/data/<SYMBOL>/aggregate_1s.csv
```

Рабочие 13 пар: `1000PEPEUSDT, ADAUSDT, BCHUSDT, BTCUSDT, DOGEUSDT, DOTUSDT,
ETHUSDT, JUPUSDT, MNTUSDT, NEARUSDT, OPUSDT, XRPUSDT, ZROUSDT`.
Актуальны до 2026-12-30 23:59 UTC (обновление 25–30.12.2026).

Если внешний диск не смонтирован:

```bash
udisksctl mount -b /dev/nvme1n1p6
```

### Обновление/добавление данных

```bash
# дозагрузка существующей пары (Bybit public daily archives, нужна сеть)
python3 data/download_aggregate_1s.py BTCUSDT 25.12.2026 30.12.2026 --append

# новая пара: временный симлинк в data/, скачать, удалить симлинк
mkdir -p data/NEWUSDT
ln -s /media/sokolovna/D/crypto_data/research_trading_strategy/data/NEWUSDT \
      data/NEWUSDT/aggregate_1s.csv
python3 data/download_aggregate_1s.py NEWUSDT 01.09.2024 30.12.2026
rm data/NEWUSDT/aggregate_1s.csv
```

`data/aggregate_1s.py` — агрегация публичных трейдов в 1s-бары (дефолтные
пути устаревшие, всегда передавать `--input`/`--output`).

## 7.3. Smoke-run `pfd_optimizer`

```bash
head -n 300001 data/BTCUSDT_short_new/aggregate_1s.csv > /tmp/slice.csv
python3 -c "from pfd_optimizer.walk_forward import optimize; \
print(optimize('cfg.yaml', '/tmp/slice.csv', '/tmp/pfd_out'))"
```

Минимальный `cfg.yaml` (все обязательные ключи `params` нужны, иначе
`KeyError`):

```yaml
params:
  interval_sec: [60]
  window_size: [60]
  sigma: [2.0]
  price_source: [vwap]
  take_profit: [0.01]
  stop_loss: [0.005]
  max_hold_sec: [3600]
walk_forward: {n_folds: 2, train_days: 1, test_days: 1}
backtest: {fee_bps: 16}
```

`optimize()` пишет в `output_dir`: `summary.json`, `results_per_fold.csv`,
`aggregate_test.csv`, `all_configs_test_metrics.csv`,
`all_configs_test_summary.csv`, `top10_*.csv`. `top10_configs.csv` всегда
сортируется по медианному test Sharpe независимо от `objective`; неизвестные
objective (включая `composite`) молча падают в `sharpe_trades`.

## 7.4. Пересборка дневных режимов `ema_20_100_c3`

Для не-BTC пар:

```bash
PYTHONPATH=research/<SYM>/regime_lsfb \
  python3 research/<SYM>/regime_lsfb/build_daily.py
PYTHONPATH=research/<SYM>/regime_lsfb \
  python3 research/<SYM>/regime_lsfb/run_regime.py
```

Для BTC используется `research/BTCUSDT/out/regime_lsfb/` (там свои
`build_daily.py`/`run_regimes.py`/`regime_lib.py`; для обновления daily OHLC
нужно перенаправить `OUT`/`SRC` в `build_daily.py` на
`research/BTCUSDT/out/regime_lsfb/daily_ohlc.csv` и пересчитать
`daily_regimes_ema_20_100_c3.csv` + `regime_periods_ema_20_100_c3.csv`).

Проверка результата:

```bash
tail -n 3 research/<SYM>/regime_lsfb/regime_periods_ema_20_100_c3.csv
```

## 7.5. Портфель и live-политика

```bash
# сделки по всем 13 парам (месячные срезы, веса, режимы, RSI)
PYTHONPATH=. python3 research/coverage/generate_portfolio.py

# анализ покрытия/метрик
PYTHONPATH=. python3 research/coverage/analyze_portfolio.py

# текущий live-снимок: extraRsi + выбранная limit/market политика
PYTHONPATH=. python3 modeling/all_pairs_select/build_current_live.py
PYTHONPATH=. python3 modeling/all_pairs_select/analyze_current_live.py
```

Для `generate_portfolio.py` внешние данные должны быть доступны по пути
`/media/sokolovna/D/crypto_data/research_trading_strategy/data/...`.
Скрипты используют временные файлы в `/tmp/opencode/...`; после каждой пары
временные slices удаляются.

## 7.6. Исследования фильтров

Запускать из корня репозитория с `PYTHONPATH=.` (многие скрипты используют
потоковое чтение 1s и memmap в `/tmp/opencode`; полный прогон всех 13 пар
занимает несколько минут и требует свободного места на диске).

```bash
# 1) Причинная подготовка признаков и сигналов по 13 парам / 19 конфигам
PYTHONPATH=. python3 modeling/continuation_filter/prepare.py

# 2) Event study и полные семейные бэктесты
PYTHONPATH=. python3 modeling/continuation_filter/event_grid.py
PYTHONPATH=. python3 modeling/continuation_filter/backtest_all_families.py

# 3) Уточняющие сетки и проверка limit N5/T5 для NEAR/BCH/BTC
PYTHONPATH=. python3 modeling/continuation_filter/refine_grid.py
PYTHONPATH=. python3 modeling/continuation_filter/refine_more.py
PYTHONPATH=. python3 modeling/continuation_filter/refine_selected_causal.py
PYTHONPATH=. python3 modeling/continuation_filter/limit_validation_causal.py
PYTHONPATH=. python3 modeling/continuation_filter/limit_validation_bch_causal.py

# 4) Причинный аудит существующих extraRsi
PYTHONPATH=. python3 modeling/continuation_filter/audit_extra_rsi_causal.py

# 5) Medium-candle сетка по всем 19 конфигам (12 768 бэктестов)
PYTHONPATH=. python3 modeling/continuation_filter/medium_candle_grid.py

# 6) RSI в продолжение тренда (JUP/OP/DOGE)
PYTHONPATH=. python3 modeling/continuation_filter/rsi_continuation_grid.py
```

Основные результаты:

| Файл | Содержимое |
|---|---|
| `modeling/continuation_filter/events_continuation.csv` | event study 9481 условий |
| `modeling/continuation_filter/backtests_all_families_merged.csv` | полные семейные бэктесты + событийные метрики |
| `modeling/continuation_filter/out/refined_selected_causal.csv` | уточняющая сетка по выбранной шестёрке |
| `out/limit_validation_causal.csv`, `out/limit_validation_bch_causal.csv` | limit N5/T5 проверки |
| `out/extra_rsi_causal_audit.csv` | аудит 5 текущих `extraRsi` |
| `out/recommendations_all.csv` | сводка по 19 конфигам (причинные статусы) |
| `out/medium_candle_backtests.csv` | 12 768 medium-candle условий |
| `out/medium_candle_summary.csv` | выбранные medium-candle кандидаты |
| `out/rsi_continuation_backtests.csv` | 288 RSI-continuation условий |
| `out/rsi_continuation_summary.csv` | выбранные RSI-continuation точки |

Исследование уровней и TradingView:

```bash
# levels/ — свои скрипты; см. levels/README.md (build_bars.py, analyze.py и т.п.)
# trading_view/ — run_utbot.py, script_research.py, daily_analysis.py
```

## 7.7. Важные ограничения воспроизводимости

- Некоторые скрипты содержат абсолютные пути к внешнему диску
  (`/media/sokolovna/D/...`) и временным папкам (`/tmp/opencode/...`).
- Модель исполнения лимитов оптимистична (касание 1s low/high без очереди).
- Запуск исследовательских скриптов не меняет `symbols/*.ini`.
- Перед изменением live-конфигов или пересчётом live-метрик см.
  [`03-live-portfolio.md`](03-live-portfolio.md) и
  [`06-causal-alignment.md`](06-causal-alignment.md).
