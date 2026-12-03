#!/usr/bin/env python3
"""Exit-rule study for ETHUSDT V5_2026_rsi50_15m (short).

Baseline: TP 5% / SL 0.5% / 48h hold / RSI<50 15m entry filter.
Tested exit improvements for a trade that goes against us:
  * opposite PFD signal (long signal while short is open)
  * RSI(14) exit at 5m / 15m above a threshold (all trades / losers only)
  * time stop: cut if not in profit after N hours
  * timed breakeven / SL tightening / lock-in after profit
  * breakeven / trailing stop
  * comb flip (order-flow imbalance turns positive)
  * N consecutive 15m closes above entry (adverse drift)

Engine: sequential, one position at a time, same fills as run_backtest
(entry at signal's close_last, TP/SL at exact threshold price, SL wins on
same-second TP+SL, 48h timeout, gap exit, fee 16 bps per side).

Usage:
    PYTHONPATH=. python3 research/ETHUSDT/short/exit_study/run_exits.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import (  # noqa: E402
    aggregate_intervals,
    compute_pfd_components,
    compute_regime_features,
    compute_signals_from_components,
)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
WINDOW_DIR = Path("/tmp/opencode/eth_windows")
TARGET = "short_20260518_20260615"
FEE_BPS = 16.0
GAP = 3600
HOLD_S = 172800
TP = 0.05
SL = 0.005
INTERVAL = 60
WINDOW = 180
SIGMA = 3.0
PZ = 0.0
INTZ = 1.0
CONFIRM = 1
DAY_MS = 86_400_000


def build_variants() -> list[tuple[str, dict]]:
    variants: list[tuple[str, dict]] = [
        ("baseline", {}),
        ("opp_signal", dict(opp=True)),
        ("comb_flip", dict(comb_flip=True)),
        ("rsi50_15m", dict(rsi_tf=15, rsi_thr=50)),
        ("rsi55_15m", dict(rsi_tf=15, rsi_thr=55)),
        ("rsi60_15m", dict(rsi_tf=15, rsi_thr=60)),
        ("rsi50_15m_loss", dict(rsi_tf=15, rsi_thr=50, rsi_loss_only=True)),
        ("rsi55_15m_loss", dict(rsi_tf=15, rsi_thr=55, rsi_loss_only=True)),
        ("rsi50_5m", dict(rsi_tf=5, rsi_thr=50)),
        ("time12_neg", dict(time_h=12)),
        ("be_1", dict(be_act=1.0)),
        ("trail_0.5_after1", dict(trail_act=1.0, trail_dist=0.5)),
        ("trail_1_after2", dict(trail_act=2.0, trail_dist=1.0)),
        ("tighten_12h_0.25", dict(tighten_h=12, tighten_sl=0.25)),
        ("lock_2pct_at_0.25", dict(lock_act=2.0, lock_sl=0.25)),
        ("above_entry_2bars", dict(above_bars=2)),
        ("above_entry_4bars", dict(above_bars=4)),
    ]
    for h in (6, 12, 18, 24):
        variants.append((f"be_after_{h}h", dict(tighten_h=h, tighten_sl=0.0)))
    for h in (12, 24):
        for x in (0.1, 0.2, 0.3):
            variants.append((f"tighten_{h}h_{x}", dict(tighten_h=h, tighten_sl=x)))
    for h in (4, 6, 8, 10, 16, 20):
        variants.append((f"tighten_{h}h_0.1", dict(tighten_h=h, tighten_sl=0.1)))
    for h in (8, 12):
        for x in (0.0, 0.1, 0.2):
            variants.append((f"notprof_{h}h_{x}", dict(time_h=h, time_min=x)))
    for k in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        variants.append((f"sl_vol_{k}", dict(sl_mult=k)))
    for x in (0.6, 0.65, 0.8, 1.0):
        variants.append((f"fixed_sl_{x}", dict(fixed_sl=x)))
    for k in (0.5, 0.7, 0.8):
        variants.append((f"sl_vol_{k}+tighten8h", dict(sl_mult=k, tighten_h=8, tighten_sl=0.1)))
    variants.append(("tighten_12h_0.05", dict(tighten_h=12, tighten_sl=0.05)))
    return variants


VARIANTS = build_variants()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def bars_from_1s(df: pd.DataFrame, minutes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    step = minutes * 60_000
    bucket = (df.ts.to_numpy(np.int64) // step) * step
    g = pd.DataFrame({"ts": bucket, "close": df.close.to_numpy(float)}).groupby("ts", sort=True)
    ts = g.ts.first().index.to_numpy(np.int64)
    close = g.close.last().to_numpy(float)
    return ts, close, rsi_wilder(pd.Series(close)).to_numpy(float)


def metrics(trades: pd.DataFrame) -> dict:
    empty = dict(trades=0, net=0.0, expectancy=0.0, win_rate=0.0, pf=0.0,
                 dd=0.0, max_losses=0, avg_hold_h=0.0)
    if trades.empty:
        return empty
    pnl = trades.sort_values("entry_ts")["pnl_pct"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 1e-12 else (999.0 if gp > 0 else 0.0)
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return dict(
        trades=int(len(pnl)),
        net=round(float(pnl.sum()), 2),
        expectancy=round(float(pnl.mean()), 3),
        win_rate=round(float((pnl > 0).mean() * 100), 1),
        pf=round(float(min(pf, 999.0)), 2),
        dd=round(dd, 2),
        max_losses=best,
        avg_hold_h=round(float(trades["hold_sec"].mean()) / 3600, 1),
    )


def find_exit(ts1: np.ndarray, high1: np.ndarray, low1: np.ndarray, close1: np.ndarray,
              entry_ts: int, entry_px: float, cfg: dict,
              opp_ts: np.ndarray, comb_ts: np.ndarray, comb_val: np.ndarray,
              bars5: tuple[np.ndarray, np.ndarray, np.ndarray],
              bars15: tuple[np.ndarray, np.ndarray, np.ndarray],
              end_ts: int, sl_pct: float = SL) -> tuple[int, str, float]:
    """Return (exit_ts, reason, exit_price) for a short entry."""
    i0 = int(np.searchsorted(ts1, entry_ts, side="right"))
    i_last = int(np.searchsorted(ts1, min(end_ts, entry_ts + HOLD_S * 1000), side="right")) - 1
    if i0 > i_last:
        return int(ts1[-1]), "timeout", float(close1[-1])

    diffs = np.diff(ts1[i0:i_last + 1])
    gap_at = np.nonzero(diffs > GAP * 1000)[0]
    gap_idx = int(i0 + gap_at[0]) if len(gap_at) else None

    tp_px = entry_px * (1.0 - TP)
    sl_px = entry_px * (1.0 + sl_pct)
    cands: list[tuple[int, str, float]] = []

    tp_hits = np.nonzero(low1[i0:i_last + 1] <= tp_px)[0]
    sl_hits = np.nonzero(high1[i0:i_last + 1] >= sl_px)[0]
    tp_i = int(i0 + tp_hits[0]) if len(tp_hits) else None
    sl_i = int(i0 + sl_hits[0]) if len(sl_hits) else None
    if sl_i is not None and (tp_i is None or sl_i <= tp_i):
        cands.append((sl_i, "sl", sl_px))
    if tp_i is not None:
        cands.append((tp_i, "tp", tp_px))

    limit_ts = min(end_ts, int(ts1[i_last]))

    if cfg.get("opp"):
        j = int(np.searchsorted(opp_ts, entry_ts, side="right"))
        if j < len(opp_ts) and opp_ts[j] <= limit_ts:
            idx = int(np.searchsorted(ts1, opp_ts[j], side="left"))
            if idx <= i_last:
                cands.append((idx, "opp", float(close1[idx])))

    if cfg.get("comb_flip"):
        j = int(np.searchsorted(comb_ts, entry_ts, side="right"))
        while j < len(comb_ts) and comb_ts[j] <= limit_ts:
            if comb_val[j] > 0:
                idx = int(np.searchsorted(ts1, comb_ts[j], side="left"))
                if idx <= i_last:
                    cands.append((idx, "comb", float(close1[idx])))
                break
            j += 1

    if cfg.get("rsi_thr") is not None:
        b_ts, _, b_val = bars15 if cfg.get("rsi_tf", 15) == 15 else bars5
        close_t = b_ts + cfg.get("rsi_tf", 15) * 60_000
        j = int(np.searchsorted(close_t, entry_ts, side="right"))
        while j < len(close_t) and close_t[j] <= limit_ts:
            if b_val[j] > cfg["rsi_thr"]:
                idx = int(np.searchsorted(ts1, close_t[j], side="left"))
                if idx <= i_last:
                    pnl = (entry_px - close1[idx]) / entry_px
                    if not cfg.get("rsi_loss_only") or pnl < 0:
                        cands.append((idx, "rsi", float(close1[idx])))
                    break
            j += 1

    if cfg.get("time_h"):
        target = entry_ts + int(cfg["time_h"]) * 3_600_000
        idx = int(np.searchsorted(ts1, target, side="left"))
        if i0 <= idx <= i_last:
            pnl = (entry_px - close1[idx]) / entry_px
            floor = cfg.get("time_min", 0.0) / 100.0
            if pnl <= floor:
                cands.append((idx, "time", float(close1[idx])))

    if cfg.get("be_act"):
        act_px = entry_px * (1.0 - cfg["be_act"] / 100.0)
        act_hits = np.nonzero(low1[i0:i_last + 1] <= act_px)[0]
        if len(act_hits):
            act_i = int(i0 + act_hits[0]) + 1
            if act_i <= i_last:
                be_hits = np.nonzero(high1[act_i:i_last + 1] >= entry_px)[0]
                if len(be_hits):
                    cands.append((int(act_i + be_hits[0]), "be", entry_px))

    if cfg.get("trail_act"):
        act_px = entry_px * (1.0 - cfg["trail_act"] / 100.0)
        act_hits = np.nonzero(low1[i0:i_last + 1] <= act_px)[0]
        if len(act_hits):
            act_i = int(i0 + act_hits[0]) + 1
            if act_i <= i_last:
                lows = low1[act_i:i_last + 1]
                highs = high1[act_i:i_last + 1]
                run_min = np.minimum.accumulate(np.minimum(lows, entry_px))
                trail_px = run_min * (1.0 + cfg["trail_dist"] / 100.0)
                hits = np.nonzero(highs >= trail_px)[0]
                if len(hits):
                    cands.append((int(act_i + hits[0]), "trail",
                                  float(min(highs[hits[0]], trail_px[hits[0]]))))

    if cfg.get("tighten_h"):
        target = entry_ts + int(cfg["tighten_h"]) * 3_600_000
        idx0 = int(np.searchsorted(ts1, target, side="left"))
        if idx0 <= i_last:
            tight_px = entry_px * (1.0 + cfg["tighten_sl"] / 100.0)
            hits = np.nonzero(high1[idx0:i_last + 1] >= tight_px)[0]
            if len(hits):
                cands.append((int(idx0 + hits[0]), "tighten", tight_px))

    if cfg.get("lock_act"):
        act_px = entry_px * (1.0 - cfg["lock_act"] / 100.0)
        act_hits = np.nonzero(low1[i0:i_last + 1] <= act_px)[0]
        if len(act_hits):
            idx0 = int(i0 + act_hits[0]) + 1
            if idx0 <= i_last:
                lock_px = entry_px * (1.0 - cfg["lock_sl"] / 100.0)
                hits = np.nonzero(high1[idx0:i_last + 1] >= lock_px)[0]
                if len(hits):
                    cands.append((int(idx0 + hits[0]), "lock", lock_px))

    if cfg.get("above_bars"):
        n = int(cfg["above_bars"])
        b_ts, b_close, _ = bars15
        close_t = b_ts + 15 * 60_000
        j = int(np.searchsorted(close_t, entry_ts, side="right"))
        streak = 0
        while j < len(close_t) and close_t[j] <= limit_ts:
            if b_close[j] > entry_px:
                streak += 1
                if streak >= n:
                    idx = int(np.searchsorted(ts1, close_t[j], side="left"))
                    if idx <= i_last:
                        cands.append((idx, "above", float(close1[idx])))
                    break
            else:
                streak = 0
            j += 1

    if gap_idx is not None:
        cands.append((gap_idx - 1, "gap", float(close1[gap_idx - 1])))

    if not cands:
        return int(ts1[i_last]), "timeout", float(close1[i_last])

    cands.sort(key=lambda x: (x[0], {"sl": 0, "tp": 0}.get(x[1], 1)))
    idx, reason, price = cands[0]
    return int(ts1[idx]), reason, float(price)


def run_variant(cfg: dict, sig_ts: np.ndarray, short_entry: np.ndarray, px: np.ndarray,
                arrays: dict, opp_ts: np.ndarray, comb_ts: np.ndarray, comb_val: np.ndarray,
                bars5, bars15, start_ts: int, end_ts: int,
                sig_px: np.ndarray | None = None) -> pd.DataFrame:
    ts1, high1, low1, close1 = arrays["ts"], arrays["high"], arrays["low"], arrays["close"]
    rows = []
    j = int(np.searchsorted(sig_ts, start_ts, side="left"))
    n = len(sig_ts)
    while j < n and sig_ts[j] <= end_ts:
        if not short_entry[j]:
            j += 1
            continue
        entry_ts = int(sig_ts[j])
        entry_px = float(px[j])
        sl_pct = SL
        if cfg.get("fixed_sl"):
            sl_pct = cfg["fixed_sl"] / 100.0
        elif cfg.get("sl_mult") and sig_px is not None and np.isfinite(sig_px[j]):
            sl_pct = float(np.clip(cfg["sl_mult"] * sig_px[j], 0.0025, 0.01))
        exit_ts, reason, exit_px = find_exit(ts1, high1, low1, close1, entry_ts, entry_px, cfg,
                                             opp_ts, comb_ts, comb_val, bars5, bars15, end_ts, sl_pct)
        raw = -1.0 * (exit_px / entry_px - 1.0)
        pnl = raw - 2.0 * FEE_BPS / 1e4
        rows.append({"entry_ts": entry_ts, "exit_ts": exit_ts,
                     "pnl_pct": round(pnl * 100, 4), "exit_reason": reason,
                     "hold_sec": (exit_ts - entry_ts) / 1000.0,
                     "sl_pct": round(sl_pct * 100, 4)})
        j = int(np.searchsorted(sig_ts, exit_ts, side="right"))
    return pd.DataFrame(rows)


def window_specs() -> list[dict]:
    specs = []
    for f in sorted(WINDOW_DIR.glob("short_*.csv")):
        _, start, end = f.stem.split("_")
        start_ts = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
        end_ts = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        specs.append(dict(label=f.stem, file=f, start=start_ts, end=end_ts,
                          days=(end_ts - start_ts + 1) / DAY_MS))
    return specs


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    specs = window_specs()
    all_rows, all_trades = [], []
    for spec in specs:
        df1 = load_aggregated_1s(str(spec["file"]))
        arrays = df_to_arrays(df1)
        dint = aggregate_intervals(df1, INTERVAL)
        comp = compute_pfd_components(dint, WINDOW, "vwap", max_gap_sec=GAP)
        regime = compute_regime_features(dint, comp, price_source="vwap",
                                         autocorr_window=0, vol_window=0, max_gap_sec=GAP)
        common = dict(
            signal_mode="reversal", confirm_intervals=CONFIRM, trend_ema_span=0,
            trend_filter_mode="aligned", trend_strength_min=0.0,
            pz_weight=PZ, intz_weight=INTZ,
            trend_prices=dint["vwap_last"].to_numpy(float),
            autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
            autocorr=regime.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
            vol_ratio_max=1e9, vol_ratio=regime.get("vol_ratio"),
            vol24_max=0.0, vol1h_max=0.0, volspike_max=0.0,
            vol24=regime.get("vol24"), vol1h=regime.get("vol1h"),
            volspike=regime.get("volspike"),
        )
        sig_short = compute_signals_from_components(dint, comp, SIGMA, direction="short", **common)
        sig_long = compute_signals_from_components(dint, comp, SIGMA, direction="long", **common)
        sig_ts = dint["close_last_ts"].to_numpy(np.int64)
        px = dint["close_last"].to_numpy(float)
        rsi15 = bars_from_1s(df1, 15)
        rsi5 = bars_from_1s(df1, 5)

        close_t = rsi15[0] + 15 * 60_000
        idx = np.searchsorted(close_t, sig_ts, side="right") - 1
        rsi_at_sig = np.full(len(sig_ts), np.nan)
        ok = idx >= 0
        rsi_at_sig[ok] = rsi15[2][idx[ok]]
        entry = (sig_short == -1) & np.isfinite(rsi_at_sig) & (rsi_at_sig < 50)
        opp_ts = sig_ts[sig_long == 1]
        comb_val = comp["comb"]

        for name, cfg in VARIANTS:
            t = run_variant(cfg, sig_ts, entry, px, arrays, opp_ts, sig_ts, comb_val,
                            rsi5, rsi15, spec["start"], spec["end"], comp["sig_px"])
            if t.empty:
                all_rows.append({"variant": name, "window": spec["label"],
                                 "window_days": round(spec["days"], 1), **metrics(t)})
                continue
            t["variant"] = name
            t["window"] = spec["label"]
            all_trades.append(t)
            all_rows.append({"variant": name, "window": spec["label"],
                             "window_days": round(spec["days"], 1), **metrics(t)})
        print(f"done {spec['label']}", flush=True)

    per_window = pd.DataFrame(all_rows)
    per_window.to_csv(RES / "exits_per_window.csv", index=False)
    trades = pd.concat(all_trades, ignore_index=True)
    trades.to_csv(RES / "exits_trades.csv", index=False)

    other_days = sum(s["days"] for s in specs if s["label"] != TARGET)
    target_days = next(s["days"] for s in specs if s["label"] == TARGET)
    rows = []
    for name, _ in VARIANTS:
        g = trades[trades.variant == name]
        for scope, part, days in (("selection", g[g.window == TARGET], target_days),
                                  ("other_short", g[g.window != TARGET], other_days),
                                  ("all_short", g, other_days + target_days)):
            m = metrics(part)
            if scope == "other_short":
                pw = per_window[(per_window.variant == name) & (per_window.window != TARGET)]
                m["positive_windows"] = int((pw.net > 0).sum())
                m["windows"] = int(len(pw))
            rows.append({"variant": name, "scope": scope, "days": round(days, 1), **m})
    agg = pd.DataFrame(rows).drop_duplicates(subset=["variant", "scope"])
    agg.to_csv(RES / "exits_aggregate.csv", index=False)

    oos = trades[trades.window != TARGET].copy()
    oos["year"] = pd.to_datetime(oos.entry_ts, unit="ms", utc=True).dt.year
    split = oos.pivot_table(index="variant", columns="year", values="pnl_pct",
                            aggfunc="sum").round(2)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print("\n=== OOS (other short windows) ===")
    print(agg[agg.scope == "other_short"][
        ["variant", "trades", "net", "expectancy", "win_rate", "pf", "dd",
         "max_losses", "avg_hold_h", "positive_windows", "windows"]].to_string(index=False))
    print("\n=== by year ===")
    print(split.to_string())
    print("\nbaseline exit reasons:")
    print(oos[oos.variant == "baseline"].exit_reason.value_counts())


if __name__ == "__main__":
    main()
