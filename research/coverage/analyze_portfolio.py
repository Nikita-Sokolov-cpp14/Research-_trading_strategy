#!/usr/bin/env python3
"""Portfolio coverage: all selected configs, each inside its own regime.

Reads the per-symbol trade files produced by generate_portfolio.py, applies
volume weights (normal = 1.0, half = 0.5), and reports:

  * share of time with at least one open position;
  * maximum number of simultaneously open positions;
  * maximum drawdown of the weighted portfolio and its year;
  * maximum run of consecutive losing trades (and its calendar duration);
  * average number of trades in a losing streak;
  * the overall equity curve (SVG + PNG).

Assumption: returns are additive (`net_pnl_pct` semantics), a trade contributes
`weight * pnl_pct` to the portfolio, no compounding.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/coverage"))
from generate_portfolio import CONFIGS, regime_intervals  # noqa: E402

IN = Path("/tmp/opencode/coverage_portfolio")
OUT = ROOT / "research/coverage"
DAY_MS = 86_400_000
MIN_MS = 60_000
START = pd.Timestamp("2024-10-31", tz="UTC")
END_EXCL = pd.Timestamp("2026-11-27", tz="UTC")  # BTC is the limiting pair
START_MS = int(START.value // 1_000_000)
END_MS = int(END_EXCL.value // 1_000_000)

WEIGHTS = {"normal": 1.0, "half": 0.5}
COLORS = {
    "1000PEPEUSDT": "#4caf50", "BTCUSDT": "#f2a900", "DOGEUSDT": "#c2a633",
    "ETHUSDT": "#627eea", "MNTUSDT": "#00bcd4", "OPUSDT": "#ff5252",
    "BCHUSDT": "#8bc34a", "ZROUSDT": "#9c27b0", "XRPUSDT": "#00acc1",
    "JUPUSDT": "#ff9800", "ADAUSDT": "#3f51b5", "DOTUSDT": "#e91e63",
    "NEARUSDT": "#795548",
}


def load_trades() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(IN.glob("*_trades.csv"))]
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.entry_ts >= START_MS) & (t.exit_ts <= END_MS)].copy()
    t["wpnl"] = t["weight"].astype(float) * t["pnl_pct"].astype(float)
    t = t.sort_values(["exit_ts", "entry_ts"]).reset_index(drop=True)
    return t


def runs_of_losses(pnl: np.ndarray) -> list[tuple[int, int]]:
    runs, i, n = [], 0, len(pnl)
    while i < n:
        if pnl[i] < 0:
            j = i
            while j + 1 < n and pnl[j + 1] < 0:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def streak_stats(g: pd.DataFrame) -> dict:
    pnl = g.pnl_pct.to_numpy(float)
    runs = runs_of_losses(pnl)
    lengths = [j - i + 1 for i, j in runs]
    if not runs:
        return dict(n_streaks=0, max_consecutive_losses=0, avg_streak_trades=0.0,
                    median_streak_trades=0.0, max_streak_days=0.0,
                    max_streak_start=None, max_streak_end=None)
    i, j = max(runs, key=lambda r: r[1] - r[0])
    t0 = int(g.entry_ts.iloc[i])
    t1 = int(g.exit_ts.iloc[j])
    return dict(
        n_streaks=len(runs),
        max_consecutive_losses=int(max(lengths)),
        avg_streak_trades=round(float(np.mean(lengths)), 2),
        median_streak_trades=round(float(np.median(lengths)), 2),
        max_streak_days=round((t1 - t0) / DAY_MS, 2),
        max_streak_start=str(pd.Timestamp(t0, unit="ms", tz="UTC")),
        max_streak_end=str(pd.Timestamp(t1, unit="ms", tz="UTC")),
    )


def drawdown(wpnl: np.ndarray, exit_ts: np.ndarray) -> dict:
    eq = np.r_[0.0, np.cumsum(wpnl)]
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    i_end = int(dd.argmax())
    i_start = int(np.argmax(eq[: i_end + 1]))
    max_dd = float(dd[i_end])
    peak_ts = str(pd.Timestamp(int(exit_ts[i_start - 1]), unit="ms", tz="UTC")) if i_start > 0 else str(START)
    trough_ts = str(pd.Timestamp(int(exit_ts[i_end - 1]), unit="ms", tz="UTC")) if i_end > 0 else str(START)
    return dict(max_drawdown_pp=round(max_dd, 2), peak_ts=peak_ts, trough_ts=trough_ts,
                year=int(pd.Timestamp(trough_ts).year), eq=eq, dd=dd,
                i_start=i_start, i_end=i_end)


def position_counts(t: pd.DataFrame, grid: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(grid)
    total = np.zeros(n + 1, dtype=np.int32)
    weight = np.zeros(n + 1, dtype=np.float64)
    per_cfg: dict[str, np.ndarray] = {}
    for cfg, g in t.groupby("config"):
        diff = np.zeros(n + 1, dtype=np.int16)
        s = np.searchsorted(grid, g.entry_ts.to_numpy(), side="left")
        e = np.searchsorted(grid, g.exit_ts.to_numpy(), side="right")
        np.add.at(diff, s, 1)
        np.add.at(diff, np.minimum(e, n), -1)
        per_cfg[cfg] = np.cumsum(diff[:-1])
        total += diff
        w = float(g.weight.iloc[0])
        np.add.at(weight, s, w)
        np.add.at(weight, np.minimum(e, n), -w)
    return np.cumsum(total[:-1]), per_cfg, np.cumsum(weight[:-1])


def intervals_mask(ints: list[tuple[int, int]], grid: np.ndarray) -> np.ndarray:
    m = np.zeros(len(grid), dtype=bool)
    for a, b in ints:
        i0 = int(np.searchsorted(grid, a, "left"))
        i1 = int(np.searchsorted(grid, b, "right"))
        if i1 > i0:
            m[i0:i1] = True
    return m


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load_trades()
    grid = np.arange(START_MS, END_MS, MIN_MS, dtype=np.int64)
    days = pd.date_range(START, END_EXCL - pd.Timedelta(minutes=1), freq="D")
    count, per_cfg, exposure = position_counts(t, grid)
    minutes = len(grid)

    share = {int(k): round(float(v) / minutes * 100, 2)
             for k, v in pd.Series(count).value_counts().sort_index().items()}

    dd = drawdown(t.wpnl.to_numpy(float), t.exit_ts.to_numpy(np.int64))
    st = streak_stats(t)
    pnl = t.pnl_pct.to_numpy(float)
    wpnl = t.wpnl.to_numpy(float)

    metrics = {
        "period": {"start": str(START), "end": str(END_EXCL - pd.Timedelta(minutes=1)),
                   "days": round(minutes / 1440, 1),
                   "note": "общий период всех пар; BTC-данные заканчиваются 2026-11-26"},
        "weights": WEIGHTS,
        "overall": {
            "share_any_pct": round(float((count > 0).mean()) * 100, 2),
            "mean_open": round(float(count.mean()), 3),
            "max_open": int(count.max()),
            "max_weighted_exposure": round(float(exposure.max()), 2),
            "minutes": int(minutes),
        },
        "drawdown": {k: dd[k] for k in ("max_drawdown_pp", "peak_ts", "trough_ts", "year")},
        "drawdown_contributors_pp": {},
        "drawdown_configs_pp": {},
        "losing_streaks": st,
        "portfolio": {
            "trades": int(len(t)),
            "net_pp": round(float(wpnl.sum()), 2),
            "wins": int((pnl > 0).sum()),
            "losses": int((pnl < 0).sum()),
            "win_rate_pct": round(float((pnl > 0).mean()) * 100, 2),
            "largest_loss_pct": round(float(pnl.min()), 2),
            "avg_hold_h": round(float(t.hold_sec.mean()) / 3600, 2),
        },
        "active": {},
        "share_by_count_pct": share,
        "per_config": {},
        "per_pair": {},
        "per_year": {},
    }

    seg = t.iloc[dd["i_start"]:dd["i_end"]]
    metrics["drawdown_contributors_pp"] = {
        k: round(float(v), 2) for k, v in seg.groupby("symbol").wpnl.sum().sort_values().items()
    }
    metrics["drawdown_configs_pp"] = {
        k: round(float(v), 2) for k, v in seg.groupby("config").wpnl.sum().sort_values().items()
    }

    active = np.zeros(len(grid), dtype=bool)
    cfg_active = {}
    for sym, cfgs in CONFIGS.items():
        for c in cfgs:
            m = intervals_mask(regime_intervals(sym, c["regime"]), grid)
            cfg_active[c["name"]] = m
            active |= m
    metrics["active"] = {
        "share_of_time_pct": round(float(active.mean()) * 100, 2),
        "share_any_within_active_pct": round(float((count[active] > 0).mean()) * 100, 2),
        "mean_open_within_active": round(float(count[active].mean()), 3),
    }

    # ---- per config -------------------------------------------------------
    for cfg, g in t.groupby("config"):
        g = g.sort_values("exit_ts")
        w = float(g.weight.iloc[0])
        d = drawdown(g.wpnl.to_numpy(float), g.exit_ts.to_numpy(np.int64))
        s = streak_stats(g)
        cnt = per_cfg[cfg]
        metrics["per_config"][cfg] = {
            "symbol": g.symbol.iloc[0],
            "regime": g.regime.iloc[0],
            "weight": w,
            "trades": int(len(g)),
            "net_pp": round(float(g.wpnl.sum()), 2),
            "net_unweighted_pct": round(float(g.pnl_pct.sum()), 2),
            "max_dd_pp": d["max_drawdown_pp"],
            "max_dd_year": d["year"],
            "max_consecutive_losses": s["max_consecutive_losses"],
            "avg_streak_trades": s["avg_streak_trades"],
            "median_streak_trades": s["median_streak_trades"],
            "max_streak_days": s["max_streak_days"],
            "share_in_position_full_pct": round(float(cnt.mean()) * 100, 2),
            "share_in_position_regime_pct": round(
                float(cnt[cfg_active[cfg]].mean()) * 100, 2) if cfg_active[cfg].any() else 0.0,
            "win_rate_pct": round(float((g.pnl_pct > 0).mean()) * 100, 2),
            "avg_hold_h": round(float(g.hold_sec.mean()) / 3600, 2),
            "largest_loss_pct": round(float(g.pnl_pct.min()), 2),
        }

    # ---- per pair ---------------------------------------------------------
    for sym, g in t.groupby("symbol"):
        g = g.sort_values("exit_ts")
        d = drawdown(g.wpnl.to_numpy(float), g.exit_ts.to_numpy(np.int64))
        s = streak_stats(g)
        cfgs = sorted(g.config.unique())
        stack = np.vstack([per_cfg[c] for c in cfgs])
        metrics["per_pair"][sym] = {
            "configs": cfgs,
            "trades": int(len(g)),
            "net_pp": round(float(g.wpnl.sum()), 2),
            "max_dd_pp": d["max_drawdown_pp"],
            "max_dd_year": d["year"],
            "max_consecutive_losses": s["max_consecutive_losses"],
            "avg_streak_trades": s["avg_streak_trades"],
            "share_any_pct": round(float((stack > 0).any(axis=0).mean()) * 100, 2),
            "mean_open": round(float(stack.sum(axis=0).mean()), 3),
            "max_open": int(stack.sum(axis=0).max()),
        }

    # ---- per year ---------------------------------------------------------
    t["year"] = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.year
    eq_after = np.r_[0.0, np.cumsum(wpnl)]
    for year, g in t.groupby("year"):
        first = int(g.index[0])
        base = float(eq_after[first])
        seg = np.r_[base, base + np.cumsum(g.wpnl.to_numpy(float))]
        peak = np.maximum.accumulate(seg)
        dd_seg = float((peak - seg).max())
        metrics["per_year"][str(year)] = {
            "trades": int(len(g)),
            "net_pp": round(float(g.wpnl.sum()), 2),
            "max_dd_pp": round(dd_seg, 2),
        }

    # ---- daily series -----------------------------------------------------
    day_idx = pd.DatetimeIndex(days)
    eq_day = pd.Series(0.0, index=day_idx)
    ex_day = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.floor("D")
    by_day = t.groupby(ex_day)["wpnl"].sum()
    eq_day = eq_day.add(by_day.reindex(day_idx).fillna(0.0), fill_value=0.0)
    eq_day = eq_day.cumsum()
    dd_day = eq_day.cummax() - eq_day

    n_days = len(day_idx)
    arr = count.reshape(n_days, 1440)
    daily = pd.DataFrame({
        "date": day_idx,
        "equity_pp": eq_day.to_numpy(),
        "drawdown_pp": dd_day.to_numpy(),
        "open_mean": arr.mean(axis=1),
        "open_max": arr.max(axis=1),
        "share_any_pct": (arr > 0).mean(axis=1) * 100,
    })
    daily.to_csv(OUT / "portfolio_daily.csv", index=False)
    t.to_csv(OUT / "portfolio_trades.csv", index=False)

    pc = pd.DataFrame(metrics["per_config"]).T
    pc.index.name = "config"
    pc.to_csv(OUT / "per_config.csv")
    pp = pd.DataFrame(metrics["per_pair"]).T
    pp.index.name = "symbol"
    pp.to_csv(OUT / "per_pair.csv")
    py = pd.DataFrame(metrics["per_year"]).T
    py.index.name = "year"
    py.to_csv(OUT / "per_year.csv")

    (OUT / "portfolio_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float))
    write_svg(daily, metrics, t)
    print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["drawdown"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["losing_streaks"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["portfolio"], ensure_ascii=False, indent=2))


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(daily: pd.DataFrame, metrics: dict, t: pd.DataFrame) -> None:
    W, H = 1600, 1100
    left, right, top = 100, 50, 120
    PW, PH = W - left - right, 700
    n = len(daily)
    x = lambda i: left + i / max(n - 1, 1) * PW
    eq = daily.equity_pp.to_numpy()
    dd = daily.drawdown_pp.to_numpy()
    ymin, ymax = min(0.0, float(eq.min())), max(0.0, float(eq.max()))
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin, ymax = ymin - pad, ymax + pad
    y = lambda v: top + PH - (v - ymin) / (ymax - ymin) * PH

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="40" font-size="25" font-weight="bold">'
             f'Портфель: кривая доходности, 19 конфигов / 13 пар</text>',
             f'<text x="{left}" y="70" font-size="14" fill="#555">'
             f'{metrics["period"]["start"][:10]} .. {metrics["period"]["end"][:10]} · '
             f'сделок {metrics["portfolio"]["trades"]} · net {metrics["portfolio"]["net_pp"]:+.1f} п.п. · '
             f'макс. просадка {metrics["drawdown"]["max_drawdown_pp"]:.1f} п.п. '
             f'({metrics["drawdown"]["year"]})</text>',
             f'<text x="{left}" y="92" font-size="14" fill="#555">'
             f'хотя бы одна позиция {metrics["overall"]["share_any_pct"]:.1f}% времени · '
             f'среднее открытых {metrics["overall"]["mean_open"]:.2f} · '
             f'максимум {metrics["overall"]["max_open"]} · '
             f'серия убытков {metrics["losing_streaks"]["max_consecutive_losses"]} '
             f'({metrics["losing_streaks"]["avg_streak_trades"]:.1f} в среднем)</text>']

    # grid + zero
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        yy = y(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="12" fill="#666" '
                     f'text-anchor="end">{v:.0f}</text>')
    if ymin < 0 < ymax:
        parts.append(f'<line x1="{left}" y1="{y(0):.1f}" x2="{left+PW}" y2="{y(0):.1f}" '
                     f'stroke="#999" stroke-width="1"/>')

    # max drawdown band
    peak_ts = pd.Timestamp(metrics["drawdown"]["peak_ts"])
    trough_ts = pd.Timestamp(metrics["drawdown"]["trough_ts"])
    i0 = int(np.searchsorted(daily.date.values, np.datetime64(peak_ts.tz_localize(None).floor("D"))))
    i1 = int(np.searchsorted(daily.date.values, np.datetime64(trough_ts.tz_localize(None).floor("D"))))
    if 0 <= i0 < i1 < n:
        parts.append(f'<rect x="{x(i0):.1f}" y="{top}" width="{max(x(i1)-x(i0),1):.1f}" '
                     f'height="{PH}" fill="#ef5350" opacity="0.10"/>')

    pts = " ".join(f"{x(i):.1f},{y(eq[i]):.1f}" for i in range(n))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#1565c0" stroke-width="2.2"/>')

    # year separators
    for year in (2025, 2026):
        i = int(np.searchsorted(daily.date.values, np.datetime64(f"{year}-01-01")))
        if 0 < i < n:
            parts.append(f'<line x1="{x(i):.1f}" y1="{top}" x2="{x(i):.1f}" y2="{top+PH}" '
                         f'stroke="#bbb" stroke-dasharray="4,4"/>')
            parts.append(f'<text x="{x(i)+5:.1f}" y="{top-8}" font-size="13" fill="#888">{year}</text>')

    # annotate final equity and max dd
    parts.append(f'<text x="{x(n-1)-6:.1f}" y="{y(eq[-1])-10:.1f}" font-size="14" fill="#1565c0" '
                 f'text-anchor="end" font-weight="bold">net {eq[-1]:+.1f}</text>')
    if 0 <= i0 < i1 < n:
        mid = (i0 + i1) // 2
        parts.append(f'<text x="{x(mid):.1f}" y="{top+18}" font-size="13" fill="#c62828" '
                     f'text-anchor="middle">max DD {metrics["drawdown"]["max_drawdown_pp"]:.1f} п.п. '
                     f'({metrics["drawdown"]["year"]})</text>')

    # panel B: open positions
    B_top = top + PH + 60
    B_h = 150
    max_open = max(int(daily.open_max.max()), 1)
    parts.append(f'<text x="{left}" y="{B_top-8}" font-size="13" fill="#333">'
                 f'одновременно открытые позиции: среднее за день (линия) и максимум (область)</text>')
    for k in range(0, max_open + 1, max(1, max_open // 4)):
        yy = B_top + B_h - k / max_open * B_h
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="12" fill="#666" '
                     f'text-anchor="end">{k}</text>')
    pts_max = " ".join(f"{x(i):.1f},{B_top + B_h - daily.open_max.iloc[i] / max_open * B_h:.1f}"
                       for i in range(n))
    pts_mean = " ".join(f"{x(i):.1f},{B_top + B_h - daily.open_mean.iloc[i] / max_open * B_h:.1f}"
                        for i in range(n))
    parts.append(f'<polygon points="{left},{B_top+B_h} {pts_max} {left+PW},{B_top+B_h}" '
                 f'fill="#90caf9" opacity="0.45"/>')
    parts.append(f'<polyline points="{pts_mean}" fill="none" stroke="#1565c0" stroke-width="1.6"/>')

    parts.append("</svg>")
    svg = OUT / "portfolio_equity.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(OUT / "portfolio_equity.png")], check=False)
    print("wrote", svg, OUT / "portfolio_equity.png")


if __name__ == "__main__":
    main()
