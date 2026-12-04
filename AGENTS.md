# AGENTS.md

Python research repo for the PFD (Price-Flow Divergence) signal: 1s Bybit trade
data -> interval aggregation -> vectorised indicator -> walk-forward grid search
-> event-driven backtest. `PFD_MODEL.md` is the model spec (Russian). The C++
live implementation it references (`trading_strategy/...`) is **not** in this
checkout; `.clang-format` is inherited and there are no C++ sources.

## Setup and verification

- Python 3.12, deps: `numpy pandas tqdm pyyaml` (no requirements/pyproject/venv
  checked in). Install: `pip install numpy pandas tqdm pyyaml`.
- No tests, linter, formatter, or CI for Python. Verify changes with a smoke run
  on a small head slice, not with pytest.
- There is no CLI. The only orchestrator is
  `pfd_optimizer.walk_forward.optimize(config_path, data_path, output_dir)`.
- Mandatory `params` keys (they are **not** defaulted and a missing one raises
  `KeyError`): `interval_sec`, `window_size`, `sigma`, `price_source`,
  `take_profit`, `stop_loss`, `max_hold_sec`.
- Grid values may be scalars or lists; every `params` key is expanded as a
  cartesian product.

```yaml
# cfg.yaml (verified minimal run)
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

```bash
head -n 300001 data/BTCUSDT_short_new/aggregate_1s.csv > /tmp/slice.csv
python3 -c "from pfd_optimizer.walk_forward import optimize; \
print(optimize('cfg.yaml', '/tmp/slice.csv', '/tmp/pfd_out'))"
```

## Data

- Files named `.csv` may be TSV. `load_aggregated_1s` sniffs `\t`, `;`, `,`;
  never call `pd.read_csv` directly on these files.
- `ts` is int64 UTC ms. Loader sorts, drops duplicate `ts` (last wins), validates
  all 9 required columns, but deliberately does not load `open`/`trade_count`
  (~1 GB saved on multi-year files).
- Working dataset: `data/BTCUSDT_short_new/aggregate_1s.csv` (~3.28M 1s rows,
  2026-10-04..2026-11-24, 219 MB). All `**/aggregate_1s.csv` are gitignored.
- Long 1s histories live **outside the repo** at
  `/media/sokolovna/D/crypto_data/research_trading_strategy/data/<SYMBOL>/aggregate_1s.csv`
  (already there: BTCUSDT, ETHUSDT, MNTUSDT). For a new pair, create a symlink
  `data/<SYMBOL>` -> that external directory, run the downloader (it writes
  `data/<SYMBOL>/aggregate_1s.csv`), then delete the symlink and point the
  scripts at the absolute external path.
- `data/download_aggregate_1s.py SYMBOL DD.MM.YYYY DD.MM.YYYY` writes
  `data/<SYMBOL>/aggregate_1s.csv`; use `--append` to extend. Requires network:
  it validates the symbol through the Bybit v5 API and downloads daily
  `public.bybit.com` archives.
- `data/aggregate_1s.py` still has inherited defaults for
  `../log_files/public_trade_data.csv` and `research_on_data/...`, which do not
  exist here; always pass `--input`/`--output`. It splits flow by `S` (Buy/Sell)
  and falls back to tick direction `L` (1,3=buy; 2,4=sell).

## Pipeline semantics

- Flow: `aggregate_intervals` -> `compute_pfd_components` ->
  `compute_regime_features` -> `compute_signals_from_components` ->
  `run_backtest` (on 1s bars) -> `compute_metrics` -> `walk_forward.optimize`.
- Signals are produced at interval close; entry timestamp is `close_last_ts`
  (last 1s bar of the interval). **Entry price is always `close_last`** in
  `optimize()` even when `price_source: vwap` — `vwap` only feeds the indicator
  and trend EMA. Exits are checked on 1s bars strictly after the entry second.
- One position at a time; signals while a position is open are ignored.
  Opposite signals do not close a trade. TP/SL exit at the exact threshold
  price; if both are touched in the same 1s bar, SL wins when
  `conservative_intrabar: true`.
- `take_profit`/`stop_loss` are fractions (`0.01` = 1%). `fee_bps` is per side
  and applied twice: `side*(exit/entry-1) - 2*fee_bps/1e4`.
- `max_gap_sec` (default `3600` in `optimize`) splits indicator/regime segments
  so each re-warms after a gap, and forces a `gap` exit at the last close before
  the outage.
- Walk-forward blocks are UTC calendar days starting at the UTC day containing
  the first `ts` (`ts // 86_400_000`), not "days with data"; folds over gappy
  data can contain empty blocks. Per-fold best is selected on train metrics and
  only reported on test; `top10_*` tables rank configs by test medians across
  folds.

## Metrics

- `net_pnl_pct` is a sum of per-trade percent returns, not compounded.
- `sharpe_trades` is per-trade `mean/std(ddof=1)*sqrt(N)`, not annualised.
- `max_drawdown_pct` is computed on the cumulative trade-PnL curve starting at
  equity 0.
- Risk filters (`min_trades`, `min_win_rate`, `min_profit_factor`,
  `max_drawdown_pct`, `min_expectancy_pct`) constrain **train** selection;
  `min_total_trades` only filters the test summary tables.
- Only `OBJECTIVE_ALIASES` in `metrics.py` plus `low_losing_streak` are honored.
  Unknown names (including `composite` from the spec) silently fall back to
  `sharpe_trades` — check the alias table before trusting an objective.

## Implementation quirks / spec deviations

- `comp["comb"]` is `pz - intz` only; `pz_weight`/`intz_weight` are applied
  later inside `compute_signals_from_components`. Don't read `comp["comb"]`
  when weights differ from 1.
- `vol24_*`/`vol1h_*` windows and `*_min_periods` from the spec are not
  configurable. Code infers bars from median interval spacing and uses
  `min_periods = max(2, bars//4)` (so vol24 is "ready" after ~6h at 60s).
- Set filter windows to `0` (off) or `>=3`: `autocorr_window` / `vol_window`
  of 1–2 are skipped by `compute_regime_features` but then raise
  `ValueError` in `compute_signals_from_components`. `trend_ema_span: 1`
  silently disables the trend filter.
- `optimize` caches PFD components per `(interval_sec, window_size,
  price_source)` and regime features per `(autocorr_window, vol_window,
  price_source)`. Preserve this grouping when editing the loop; otherwise the
  grid becomes dramatically slower.
- Legacy helpers not used by `optimize()`: `PFDConfig` (stale defaults),
  `compute_pfd_signals`, `backtest_on_intervals`, `run_backtest_trailing`,
  `utils.attach_close_last_ts`. They are wrappers/experiments, not the main
  path.
- `optimize` writes to `output_dir`: `summary.json`, `results_per_fold.csv`,
  `aggregate_test.csv`, `all_configs_test_metrics.csv`,
  `all_configs_test_summary.csv`, `top10_*.csv`. `top10_configs.csv` is always
  sorted by median test Sharpe, regardless of `objective`.
- Docstrings/comments in `data/*.py` and all of `PFD_MODEL.md` are Russian;
  keep that language when editing them.
