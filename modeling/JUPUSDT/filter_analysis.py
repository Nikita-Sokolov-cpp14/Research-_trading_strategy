#!/usr/bin/env python3
"""JUPUSDT SC2 entry-filter study (event study + proper one-position backtest).

Question: SC2 takes counter-trend longs inside the daily `short` regime.
The live window showed two visually suspicious patterns:
  1) entry during a strong local downtrend ("falling knife");
  2) entry after price had already rebounded strongly ("late long").

This script checks both on the full causal history of SC2:
  * builds 5m/1h/4h/daily features at every signal timestamp;
  * counts how often each condition occurred before the live window and how
    those trades closed (TP / SL / timeout);
  * re-runs `simulate_market` on filtered signals, so one-position blocking
    and replacement entries are handled correctly (not just post-hoc removal).

Outputs (modeling/JUPUSDT):
  event_study.csv
  filter_backtest.csv
  filter_windows.csv

Usage:
  PYTHONPATH=. python3 modeling/JUPUSDT/filter_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))

from generate_portfolio import (  # noqa: E402
    GAP, compute_pfd_components, compute_regime_features,
    compute_signals_from_components, mask_ts, regime_intervals,
)
from limit_model import simulate_market  # noqa: E402
from pfd_optimizer.data_loader import df_to_arrays, load_aggregated_1s  # noqa: E402
from pfd_optimizer.pfd_indicator import aggregate_intervals  # noqa: E402

DATA = Path("/media/sokolovna/D/crypto_data/research_trading_strategy/data/JUPUSDT/aggregate_1s.csv")
REGIME = ROOT / "research/JUPUSDT/regime_lsfb/regime_periods_ema_20_100_c3.csv"
DAILY = ROOT / "research/JUPUSDT/regime_lsfb/daily_ohlc.csv"
OUT = Path(__file__).resolve().parent
LIVE_START = int(pd.Timestamp("2026-12-14 20:00:00", tz="UTC").value // 1_000_000)
GAP_MS = GAP * 1000
TP = 0.06
SL = 0.0075


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    al = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = ag / al.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out[(al == 0) & (ag > 0)] = 100
    out[(al == 0) & (ag == 0)] = 50
    return out


def build_5m(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame({
        "ts": df.ts.to_numpy(np.int64),
        "high": df.high.to_numpy(float),
        "low": df.low.to_numpy(float),
        "close": df.close.to_numpy(float),
    })
    x["bucket"] = (x.ts // 300_000) * 300_000
    g = x.groupby("bucket", sort=True)
    return g.agg(high=("high", "max"), low=("low", "min"),
                 close=("close", "last")).reset_index()


def resample_features(bars: pd.DataFrame, period_ms: int, prefix: str,
                      ret_periods: list[int], ema_spans: list[int]) -> pd.DataFrame:
    tmp = bars.assign(k=(bars.bucket // period_ms) * period_ms)
    g = tmp.groupby("k", sort=True)
    b = g.agg(high=("high", "max"), low=("low", "min"),
              close=("close", "last")).reset_index()
    c = b.close.astype(float)
    out = pd.DataFrame({"k": b.k})
    for n in ret_periods:
        out[f"{prefix}_ret_{n}"] = c / c.shift(n) - 1
    for n in ema_spans:
        e = c.ewm(span=n, adjust=False).mean()
        out[f"{prefix}_dist_ema{n}"] = c / e - 1
    out[f"{prefix}_rsi14"] = rsi(c, 14)
    return out


def features_for_signals(df: pd.DataFrame, sig_ts: np.ndarray) -> pd.DataFrame:
    bars = build_5m(df)
    close = bars.close.astype(float)
    f5 = pd.DataFrame({"bucket": bars.bucket, "px": close})
    for n, label in [(12, "1h"), (24, "2h"), (48, "4h"), (144, "12h"),
                     (288, "1d"), (864, "3d"), (2016, "7d")]:
        f5[f"ret_{label}_5m"] = close / close.shift(n) - 1
    for n in (20, 50, 100, 200):
        e = close.ewm(span=n, adjust=False).mean()
        f5[f"dist_ema{n}_5m"] = close / e - 1
    f5["rsi14_5m"] = rsi(close, 14)

    f1 = resample_features(bars, 3_600_000, "h1", [2, 4, 12, 24, 72, 168], [20, 50, 100, 200])
    f4 = resample_features(bars, 14_400_000, "h4", [1, 2, 3, 6, 12, 30], [20, 50, 100, 200])

    d = pd.read_csv(DAILY)
    d["day_ms"] = pd.to_datetime(d["date"], utc=True).astype("int64") // 1000
    d = d.sort_values("day_ms").reset_index(drop=True)
    cd = d.close.astype(float)
    fd = pd.DataFrame({"day_ms": d.day_ms})
    for n in (1, 2, 3, 5, 7, 14, 30):
        fd[f"d_ret_{n}d"] = cd / cd.shift(n) - 1
    for n in (20, 50, 100, 200):
        e = cd.ewm(span=n, adjust=False).mean()
        fd[f"d_dist_ema{n}"] = cd / e - 1
    fd["d_rsi14"] = rsi(cd, 14)

    feat = pd.DataFrame({"ts": sig_ts})
    feat["bucket"] = ((sig_ts - 1) // 300_000) * 300_000
    feat["h"] = ((sig_ts - 1) // 3_600_000) * 3_600_000
    feat["h4"] = ((sig_ts - 1) // 14_400_000) * 14_400_000
    feat["day_prev"] = ((sig_ts // 86_400_000) * 86_400_000) - 86_400_000
    feat = feat.merge(f5, on="bucket", how="left")
    feat = feat.merge(f1, left_on="h", right_on="k", how="left").drop(columns="k")
    feat = feat.merge(f4, left_on="h4", right_on="k", how="left").drop(columns="k")
    feat = feat.merge(fd, left_on="day_prev", right_on="day_ms", how="left").drop(columns="day_ms")
    if len(feat) != len(sig_ts):
        raise RuntimeError("feature merge changed row count")
    return feat


def metrics(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(n=0, tp=0, sl=0, timeout=0, net=0.0, dd=0.0, max_losses=0)
    x = t.sort_values("entry_ts")
    p = x.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(x.sort_values("exit_ts").pnl_pct.to_numpy(float))]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in p:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return dict(
        n=len(x),
        tp=int((x.exit_type == "tp").sum()),
        sl=int((x.exit_type == "sl").sum()),
        timeout=int((x.exit_type == "timeout").sum()),
        net=round(float(p.sum()), 2),
        dd=round(dd, 2),
        max_losses=int(best),
    )


def short_periods() -> list[tuple[int, int, str]]:
    rp = pd.read_csv(REGIME, parse_dates=["start", "end"])
    short = rp[rp.regime == "short"]
    out = []
    for r in short.itertuples():
        s = int(pd.Timestamp(r.start, tz="UTC").value // 1_000_000)
        e = int((pd.Timestamp(r.end, tz="UTC") + pd.Timedelta(days=1)).value // 1_000_000) - 1
        label = f"{pd.Timestamp(r.start).strftime('%Y-%m-%d')}..{pd.Timestamp(r.end).strftime('%Y-%m-%d')}"
        out.append((s, e, label))
    return out


def main() -> None:
    print("loading JUP 1s data...", flush=True)
    df = load_aggregated_1s(str(DATA))
    arrays = df_to_arrays(df)
    gap_pos = np.flatnonzero(np.diff(arrays["ts"]) > GAP_MS)

    dint = aggregate_intervals(df, 300)
    ts = dint["close_last_ts"].to_numpy(np.int64)
    px = dint["close_last"].to_numpy(float)
    comp = compute_pfd_components(dint, 60, "vwap", max_gap_sec=GAP)
    reg = compute_regime_features(dint, comp, price_source="vwap",
                                  autocorr_window=0, vol_window=0, max_gap_sec=GAP)
    sig = compute_signals_from_components(
        dint, comp, 3.0, signal_mode="reversal", confirm_intervals=1,
        trend_ema_span=0, trend_filter_mode="aligned", direction="long",
        pz_weight=0.0, intz_weight=1.0,
        trend_prices=dint["vwap_last"].to_numpy(float), trend_strength_min=0.0,
        autocorr_window=0, autocorr_mode="follow", autocorr_threshold=0.0,
        autocorr=reg.get("autocorr"), vol_window=0, vol_ratio_min=0.0,
        vol_ratio_max=1e9, vol_ratio=reg.get("vol_ratio"), vol24_max=0.0,
        vol1h_max=0.0, volspike_max=0.0, vol24=reg.get("vol24"),
        vol1h=reg.get("vol1h"), volspike=reg.get("volspike"),
    )
    sig = np.where(mask_ts(ts, regime_intervals("JUPUSDT", "short")), sig, 0)
    nz = sig != 0
    s_ts, s_dir, s_px = ts[nz], sig[nz].astype(np.int8), px[nz]
    feat = features_for_signals(df, s_ts)
    print(f"signals={len(s_ts)}, rows={len(df):,}", flush=True)

    base = simulate_market(s_ts, s_dir, s_px, arrays, gap_pos, tp=TP, sl=SL)
    base_hist = base[base.entry_ts < LIVE_START].merge(
        feat, left_on="entry_ts", right_on="ts", how="left")
    base_hist["year"] = pd.to_datetime(base_hist.entry_ts, unit="ms", utc=True).dt.tz_convert(
        "Europe/Moscow").dt.year

    # ---- event study on the 111 historical SC2 trades ----
    def event_row(group: str, rule: str, mask: pd.Series) -> dict:
        ex = base_hist[mask]
        keep = base_hist[~mask]
        return dict(
            group=group, rule=rule, cut_n=len(ex),
            cut_pct=round(len(ex) / len(base_hist) * 100, 1),
            cut_tp=int((ex.exit_type == "tp").sum()),
            cut_sl=int((ex.exit_type == "sl").sum()),
            cut_timeout=int((ex.exit_type == "timeout").sum()),
            cut_net=round(float(ex.pnl_pct.sum()), 2),
            keep_n=len(keep), keep_tp=int((keep.exit_type == "tp").sum()),
            keep_net=round(float(keep.pnl_pct.sum()), 2),
        )

    event_rows = []
    rules1 = [
        ("4h RSI14 < 35", base_hist.h4_rsi14 < 35),
        ("4h RSI14 < 30", base_hist.h4_rsi14 < 30),
        ("1h RSI14 < 30", base_hist.h1_rsi14 < 30),
        ("1h RSI14 < 35", base_hist.h1_rsi14 < 35),
        ("1h ret24 <= -8%", base_hist.h1_ret_24 <= -0.08),
        ("1h ret24 <= -6%", base_hist.h1_ret_24 <= -0.06),
        ("1h px <= EMA50 -4%", base_hist.h1_dist_ema50 <= -0.04),
        ("4h ret6 <= -6%", base_hist.h4_ret_6 <= -0.06),
        ("4h ret6 <= -8%", base_hist.h4_ret_6 <= -0.08),
        ("1d ret1 <= -8%", base_hist.ret_1d_5m <= -0.08),
    ]
    rules2 = [
        ("1h RSI14 >= 60", base_hist.h1_rsi14 >= 60),
        ("1h RSI14 >= 65", base_hist.h1_rsi14 >= 65),
        ("1h px >= EMA50 +2%", base_hist.h1_dist_ema50 >= 0.02),
        ("4h RSI14 >= 60", base_hist.h4_rsi14 >= 60),
        ("3d ret >= +8%", base_hist.ret_3d_5m >= 0.08),
        ("3d ret >= +10%", base_hist.ret_3d_5m >= 0.10),
        ("3d ret >= +12%", base_hist.ret_3d_5m >= 0.12),
        ("72h ret >= +10%", base_hist.h1_ret_72 >= 0.10),
        ("7d ret > 0", base_hist.d_ret_7d > 0),
        ("7d ret >= +2%", base_hist.d_ret_7d >= 0.02),
        ("7d ret >= +5%", base_hist.d_ret_7d >= 0.05),
    ]
    for rule, mask in rules1:
        event_rows.append(event_row("strong_countertrend", rule, mask))
    for rule, mask in rules2:
        event_rows.append(event_row("already_long", rule, mask))
    pd.DataFrame(event_rows).to_csv(OUT / "event_study.csv", index=False)

    # ---- proper filtered backtests ----
    filters = {
        "baseline": np.ones(len(s_ts), dtype=bool),
        "h4_rsi14<30": ~(feat.h4_rsi14 < 30).to_numpy(),
        "h4_rsi14<35": ~(feat.h4_rsi14 < 35).to_numpy(),
        "h4_rsi14<38": ~(feat.h4_rsi14 < 38).to_numpy(),
        "d_ret_7d>=2%": ~(feat.d_ret_7d >= 0.02).to_numpy(),
        "h4_rsi14<35 + d_ret_7d>=2%": ~((feat.h4_rsi14 < 35) |
                                         (feat.d_ret_7d >= 0.02)).to_numpy(),
    }
    periods = short_periods()

    def period_label(ts_ms: int) -> str:
        for s, e, label in periods:
            if s <= ts_ms <= e:
                return label
        return "outside"

    bt_rows = []
    window_rows = []
    for name, mask in filters.items():
        t = simulate_market(s_ts[mask], s_dir[mask], s_px[mask], arrays, gap_pos,
                            tp=TP, sl=SL)
        t["year"] = pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.tz_convert(
            "Europe/Moscow").dt.year
        t["label"] = t.entry_ts.map(period_label)
        for scope, part in [("all", t), ("hist", t[t.entry_ts < LIVE_START]),
                            ("live", t[t.entry_ts >= LIVE_START])]:
            bt_rows.append(dict(filter=name, scope=scope, **metrics(part)))
        for year, part in t[t.entry_ts < LIVE_START].groupby("year"):
            bt_rows.append(dict(filter=name, scope=f"hist_{int(year)}", **metrics(part)))
        for _, _, label in periods:
            part = t[(t.entry_ts < LIVE_START) & (t.label == label)]
            window_rows.append(dict(filter=name, window=label, **metrics(part)))

    pd.DataFrame(bt_rows).to_csv(OUT / "filter_backtest.csv", index=False)
    pd.DataFrame(window_rows).to_csv(OUT / "filter_windows.csv", index=False)
    print("wrote", OUT / "event_study.csv")
    print("wrote", OUT / "filter_backtest.csv")
    print("wrote", OUT / "filter_windows.csv")


if __name__ == "__main__":
    main()
