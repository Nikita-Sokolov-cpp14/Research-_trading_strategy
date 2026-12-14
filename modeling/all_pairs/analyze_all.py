#!/usr/bin/env python3
"""Compare market vs limit trades for all 13 working pairs.

Reads modeling/all_pairs/trades_market/*.csv and trades_limit/*.csv,
clips to the common coverage period, applies weights, and writes:
  per_pair.csv, per_config.csv, portfolio_metrics.json,
  portfolio_daily.csv, portfolio_equity.svg/.png, per_pair_delta.svg/.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))
import analyze_portfolio as ap  # noqa: E402

HERE = Path(__file__).resolve().parent
IN_M = HERE / "trades_market"
IN_L = HERE / "trades_limit"
DAY_MS = ap.DAY_MS
MIN_MS = ap.MIN_MS
START = ap.START
END_EXCL = ap.END_EXCL
START_MS = ap.START_MS
END_MS = ap.END_MS
COL_M = "#546e7a"
COL_L = "#2e7d32"


def load_dir(path: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(path.glob("*.csv"))]
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.entry_ts >= START_MS) & (t.exit_ts <= END_MS)].copy()
    t["wpnl"] = t["weight"].astype(float) * t["pnl_pct"].astype(float)
    return t.sort_values(["exit_ts", "entry_ts"]).reset_index(drop=True)


def portfolio_metrics(t: pd.DataFrame) -> dict:
    grid = np.arange(START_MS, END_MS, MIN_MS, dtype=np.int64)
    count, per_cfg, exposure = ap.position_counts(t, grid)
    d = ap.drawdown(t.wpnl.to_numpy(float), t.exit_ts.to_numpy(np.int64))
    s = ap.streak_stats(t)
    pnl = t.pnl_pct.to_numpy(float)
    wpnl = t.wpnl.to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp, gl = wins.sum(), -losses.sum()
    share = {int(k): round(float(v) / len(grid) * 100, 2)
             for k, v in pd.Series(count).value_counts().sort_index().items()}
    return {
        "trades": int(len(t)),
        "net_pp": round(float(wpnl.sum()), 2),
        "pf": round(float(gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)), 3),
        "max_drawdown_pp": d["max_drawdown_pp"],
        "dd_peak_ts": d["peak_ts"],
        "dd_trough_ts": d["trough_ts"],
        "dd_year": d["year"],
        "max_consecutive_losses": s["max_consecutive_losses"],
        "avg_loss_streak": s["avg_streak_trades"],
        "median_loss_streak": s["median_streak_trades"],
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
        "avg_hold_h": round(float(t.hold_sec.mean() / 3600), 2),
        "share_any_pct": round(float((count > 0).mean() * 100), 2),
        "mean_open": round(float(count.mean()), 3),
        "max_open": int(count.max()),
        "max_weighted_exposure": round(float(exposure.max()), 2),
        "share_by_count_pct": share,
    }


def per_pair(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, g in t.groupby("symbol"):
        g = g.sort_values("exit_ts")
        d = ap.drawdown(g.wpnl.to_numpy(float), g.exit_ts.to_numpy(np.int64))
        s = ap.streak_stats(g)
        pnl = g.pnl_pct.to_numpy(float)
        wins, losses = pnl[pnl > 0], pnl[pnl < 0]
        gp, gl = wins.sum(), -losses.sum()
        tp = g[g.exit_type.isin(["tp", "tp_limit", "tp_market"])]
        rows.append(dict(
            symbol=sym,
            configs=", ".join(sorted(g.config.unique())),
            trades=int(len(g)),
            net_pp=round(float(g.wpnl.sum()), 2),
            pf=round(float(gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)), 3),
            max_dd_pp=d["max_drawdown_pp"],
            max_dd_year=d["year"],
            max_losses=s["max_consecutive_losses"],
            avg_loss_streak=s["avg_streak_trades"],
            win_rate_pct=round(float((pnl > 0).mean() * 100), 2),
            avg_hold_h=round(float(g.hold_sec.mean() / 3600), 2),
            entry_limit_pct=round(float((g.entry_type == "limit").mean() * 100), 2),
            tp_limit_pct=round(float((tp.exit_type == "tp_limit").mean() * 100) if len(tp) else 0.0, 2),
        ))
    return pd.DataFrame(rows)


def per_config(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg, g in t.groupby("config"):
        g = g.sort_values("exit_ts")
        d = ap.drawdown(g.wpnl.to_numpy(float), g.exit_ts.to_numpy(np.int64))
        s = ap.streak_stats(g)
        pnl = g.pnl_pct.to_numpy(float)
        rows.append(dict(
            config=cfg, symbol=g.symbol.iloc[0], regime=g.regime.iloc[0],
            weight=float(g.weight.iloc[0]), trades=int(len(g)),
            net_pp=round(float(g.wpnl.sum()), 2),
            max_dd_pp=d["max_drawdown_pp"], max_dd_year=d["year"],
            max_losses=s["max_consecutive_losses"],
            avg_loss_streak=s["avg_streak_trades"],
            win_rate_pct=round(float((pnl > 0).mean() * 100), 2),
            entry_limit_pct=round(float((g.entry_type == "limit").mean() * 100), 2),
        ))
    return pd.DataFrame(rows).sort_values("net_pp", ascending=False)


def equity_daily(t: pd.DataFrame) -> pd.Series:
    days = pd.date_range(START, END_EXCL - pd.Timedelta(minutes=1), freq="D")
    ex_day = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.floor("D")
    by_day = t.groupby(ex_day)["wpnl"].sum().reindex(days).fillna(0.0)
    return by_day.cumsum()


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_equity_svg(days, eq_m: pd.Series, eq_l: pd.Series, mm: dict, ml: dict) -> None:
    W, H = 1350, 820
    left, right, top = 90, 40, 120
    PW = W - left - right
    A_top, A_h = top + 10, 480
    B_top, B_h = A_top + A_h + 80, 120
    ymin = min(0.0, float(eq_m.min()), float(eq_l.min()))
    ymax = max(float(eq_m.max()), float(eq_l.max()))
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin, ymax = ymin - pad, ymax + pad
    n = len(days)
    x = lambda i: left + i / max(n - 1, 1) * PW
    yA = lambda v: A_top + A_h - (v - ymin) / (ymax - ymin) * A_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="40" font-size="24" font-weight="bold">'
             f'Все 13 пар: доходность портфеля, market vs limit (T=5 c, N=10)</text>',
             f'<text x="{left}" y="68" font-size="14" fill="#555">'
             f'{START.date()} .. {(END_EXCL - pd.Timedelta(minutes=1)).date()} · '
             f'market {mm["net_pp"]:+.1f} п.п. (DD {mm["max_drawdown_pp"]:.1f}) · '
             f'limit {ml["net_pp"]:+.1f} п.п. (DD {ml["max_drawdown_pp"]:.1f}) · '
             f'Δ {ml["net_pp"] - mm["net_pp"]:+.1f} п.п.</text>']
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        yy = yA(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="12" fill="#666" '
                     f'text-anchor="end">{v:.0f}</text>')
    if ymin < 0 < ymax:
        parts.append(f'<line x1="{left}" y1="{yA(0):.1f}" x2="{left+PW}" y2="{yA(0):.1f}" '
                     f'stroke="#999"/>')

    def line(eq, color, width):
        pts = " ".join(f"{x(i):.1f},{yA(v):.1f}" for i, v in enumerate(eq))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    line(eq_m.to_numpy(), COL_M, 2.0)
    line(eq_l.to_numpy(), COL_L, 2.6)
    parts.append(f'<text x="{left+10}" y="{top-6}" font-size="13" fill="{COL_M}">'
                 f'market (база): {mm["net_pp"]:+.1f} п.п.</text>')
    parts.append(f'<text x="{left+230}" y="{top-6}" font-size="13" fill="{COL_L}">'
                 f'limit T=5: {ml["net_pp"]:+.1f} п.п.</text>')

    for year in (2025, 2026):
        i = int(np.searchsorted(days.values, np.datetime64(f"{year}-01-01")))
        if 0 < i < n:
            parts.append(f'<line x1="{x(i):.1f}" y1="{A_top}" x2="{x(i):.1f}" y2="{A_top+A_h}" '
                         f'stroke="#bbb" stroke-dasharray="4,4"/>')
            parts.append(f'<text x="{x(i)+5:.1f}" y="{A_top-8}" font-size="12" fill="#888">{year}</text>')

    # bottom: cumulative delta
    delta = (eq_l - eq_m).to_numpy()
    dmin, dmax = float(delta.min()), float(delta.max())
    pad2 = (dmax - dmin) * 0.15 or 1.0
    dmin, dmax = dmin - pad2, dmax + pad2
    yB = lambda v: B_top + B_h - (v - dmin) / (dmax - dmin) * B_h
    parts.append(f'<text x="{left}" y="{B_top-10}" font-size="13" fill="#333">'
                 f'накопленная разница limit − market, п.п.</text>')
    parts.append(f'<line x1="{left}" y1="{yB(0):.1f}" x2="{left+PW}" y2="{yB(0):.1f}" stroke="#999"/>')
    pts = " ".join(f"{x(i):.1f},{yB(v):.1f}" for i, v in enumerate(delta))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#ef6c00" stroke-width="2"/>')
    parts.append("</svg>")
    svg = HERE / "portfolio_equity.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(HERE / "portfolio_equity.png")], check=False)
    print("wrote", svg, HERE / "portfolio_equity.png")


def write_pair_svg(pm: pd.DataFrame, pl: pd.DataFrame) -> None:
    d = pm.merge(pl, on="symbol", suffixes=("_m", "_l"), how="outer")
    d = d.sort_values("net_pp_m", ascending=True)
    W, H = 1200, 760
    left, right, top = 130, 40, 90
    PW = W - left - right
    row_h = (H - top - 50) / max(len(d), 1)
    vmax = max(0.0, float(d[["net_pp_m", "net_pp_l"]].max().max()))
    vmin = min(0.0, float(d[["net_pp_m", "net_pp_l"]].min().min()))
    span = vmax - vmin or 1.0
    x0 = left + (0.0 - vmin) / span * PW
    sx = lambda v: x0 + (v - 0.0) / span * PW

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="38" font-size="22" font-weight="bold">'
             f'Net по парам: market vs limit (T=5 c, N=10)</text>',
             f'<text x="{left}" y="62" font-size="13" fill="#555">'
             f'market — серый, limit — зелёный; подпись справа — Δ (limit − market), п.п.</text>',
             f'<line x1="{x0:.1f}" y1="{top-10}" x2="{x0:.1f}" y2="{H-30}" stroke="#999"/>']
    for k in range(len(d)):
        r = d.iloc[k]
        y = top + k * row_h
        bh = row_h * 0.34
        parts.append(f'<text x="{left-10}" y="{y+row_h*0.55:.1f}" font-size="12" '
                     f'text-anchor="end" fill="#222">{esc(r.symbol.replace("USDT",""))}</text>')
        for val, color, dy in [(r.net_pp_m, COL_M, 0.10), (r.net_pp_l, COL_L, 0.54)]:
            xa, xb = sorted([x0, sx(val)])
            parts.append(f'<rect x="{xa:.1f}" y="{y+row_h*dy:.1f}" width="{max(xb-xa,0.6):.1f}" '
                         f'height="{bh:.1f}" fill="{color}" opacity="0.9"/>')
        delta = r.net_pp_l - r.net_pp_m
        parts.append(f'<text x="{W-right-2}" y="{y+row_h*0.55:.1f}" font-size="11" '
                     f'text-anchor="end" fill="{"#2e7d32" if delta >= 0 else "#c62828"}">'
                     f'{delta:+.1f}</text>')
    parts.append("</svg>")
    svg = HERE / "per_pair_delta.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(HERE / "per_pair_delta.png")], check=False)
    print("wrote", svg, HERE / "per_pair_delta.png")


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    tm = load_dir(IN_M)
    tl = load_dir(IN_L)
    pm = per_pair(tm)
    pl = per_pair(tl)
    cm = per_config(tm)
    cl = per_config(tl)
    mm = portfolio_metrics(tm)
    ml = portfolio_metrics(tl)

    pm.to_csv(HERE / "per_pair_market.csv", index=False)
    pl.to_csv(HERE / "per_pair_limit.csv", index=False)
    cm.to_csv(HERE / "per_config_market.csv", index=False)
    cl.to_csv(HERE / "per_config_limit.csv", index=False)
    pd.DataFrame([mm]).to_csv(HERE / "portfolio_market.csv", index=False)
    pd.DataFrame([ml]).to_csv(HERE / "portfolio_limit.csv", index=False)

    eq_m = equity_daily(tm)
    eq_l = equity_daily(tl)
    daily = pd.DataFrame({
        "date": eq_m.index,
        "equity_market": eq_m.to_numpy(),
        "equity_limit": eq_l.to_numpy(),
        "delta": (eq_l - eq_m).to_numpy(),
    })
    daily.to_csv(HERE / "portfolio_daily.csv", index=False)

    metrics = {"market": mm, "limit": ml,
               "delta_net_pp": round(ml["net_pp"] - mm["net_pp"], 2)}
    (HERE / "portfolio_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float))
    write_equity_svg(eq_m.index, eq_m, eq_l, mm, ml)
    write_pair_svg(pm, pl)

    # console summary
    print("\nPER PAIR")
    d = pm.merge(pl, on="symbol", suffixes=("_m", "_l"))
    d["delta"] = d.net_pp_l - d.net_pp_m
    print(d[["symbol", "configs_m", "trades_m", "net_pp_m", "trades_l", "net_pp_l",
             "delta", "max_dd_pp_m", "max_dd_pp_l", "max_losses_m", "max_losses_l",
             "entry_limit_pct_l", "tp_limit_pct_l"]].sort_values("net_pp_m", ascending=False).to_string(index=False))
    print("\nPORTFOLIO market:", {k: mm[k] for k in ("trades", "net_pp", "pf", "max_drawdown_pp",
          "dd_year", "max_consecutive_losses", "avg_loss_streak", "win_rate_pct",
          "share_any_pct", "mean_open", "max_open", "max_weighted_exposure")})
    print("PORTFOLIO limit: ", {k: ml[k] for k in ("trades", "net_pp", "pf", "max_drawdown_pp",
          "dd_year", "max_consecutive_losses", "avg_loss_streak", "win_rate_pct",
          "share_any_pct", "mean_open", "max_open", "max_weighted_exposure")})


if __name__ == "__main__":
    main()
