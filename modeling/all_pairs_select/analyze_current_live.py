#!/usr/bin/env python3
"""Analyze the current live portfolio on fresh data (through 2026-12-19).

Inputs: modeling/all_pairs_select/current_fresh/*_trades.csv
(produced by build_current_live.py with fees unchanged: market 16 bps,
limit 6.4 bps and adopted hybrid N=5/T=5 policy + extra RSI filters).

Outputs (modeling/all_pairs_select):
  hybrid_trades.csv          current live trades (filtered + adopted policy)
  hybrid_results.json        current live metrics + comparison variants
  hybrid_per_pair.csv        per-pair current live vs unfiltered policy
  hybrid_daily.csv           daily equity curves for chart data
  hybrid_equity.svg/.png     current live equity chart
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modeling/all_pairs"))
sys.path.insert(0, str(ROOT / "research/coverage"))
import analyze_all as aa  # noqa: E402
import analyze_portfolio as ap  # noqa: E402

HERE = Path(__file__).resolve().parent
FRESH = HERE / "current_fresh"
START = pd.Timestamp("2024-10-31", tz="UTC")
END_EXCL = pd.Timestamp("2026-12-20", tz="UTC")
START_MS = int(START.value // 1_000_000)
END_MS = int(END_EXCL.value // 1_000_000)
# patch module globals used by aa.portfolio_metrics / equity helpers
aa.START = START
aa.END_EXCL = END_EXCL
aa.START_MS = START_MS
aa.END_MS = END_MS

FILTERS = {
    "DOGE_S1": {"direction": "short", "rsi_tf": "4h", "condition": "> 70"},
    "JUP_SC2": {"direction": "long", "rsi_tf": "1h", "condition": "< 40"},
    "MNT_FL1": {"direction": "long", "rsi_tf": "1d", "condition": "< 40"},
    "XRP_XC4": {"direction": "short", "rsi_tf": "8h", "condition": "> 70"},
    "BTC_F1t3": {"direction": "long", "rsi_tf": "30m", "condition": "< 35"},
}
LIMIT_PAIRS = ["BCHUSDT", "BTCUSDT", "DOTUSDT", "ETHUSDT", "NEARUSDT"]
COLORS = {"current_live": "#1565c0", "baseline_policy": "#ef6c00",
          "market_filtered": "#2e7d32"}
LABELS = {
    "current_live": "Текущий live: фильтры + гибрид N=5/T=5",
    "baseline_policy": "Без новых фильтров (та же гибрид-политика)",
    "market_filtered": "Market-only с фильтрами (справочно)",
}


def load(name: str) -> pd.DataFrame:
    t = pd.read_csv(FRESH / f"{name}_trades.csv")
    t = t[(t.entry_ts >= START_MS) & (t.exit_ts <= END_MS)].copy()
    t["wpnl"] = t["weight"].astype(float) * t["pnl_pct"].astype(float)
    return t.sort_values(["exit_ts", "entry_ts"]).reset_index(drop=True)


def equity_daily(t: pd.DataFrame) -> pd.Series:
    days = pd.date_range(START, END_EXCL - pd.Timedelta(minutes=1), freq="D")
    ex_day = pd.to_datetime(t.exit_ts, unit="ms", utc=True).dt.floor("D")
    return t.groupby(ex_day)["wpnl"].sum().reindex(days).fillna(0.0).cumsum()


def per_year(t: pd.DataFrame) -> dict:
    x = t.copy()
    x["year"] = pd.to_datetime(x.exit_ts, unit="ms", utc=True).dt.year
    out = {}
    for year, g in x.groupby("year"):
        g = g.sort_values("exit_ts")
        eq = np.r_[0.0, np.cumsum(g.wpnl.to_numpy(float))]
        peak = np.maximum.accumulate(eq)
        dd = peak - eq
        i_end = int(dd.argmax())
        i_start = int(np.argmax(eq[: i_end + 1]))
        year_start = pd.Timestamp(f"{int(year)}-01-01", tz="UTC")
        peak_ts = (year_start if i_start == 0 else
                   pd.Timestamp(int(g.exit_ts.iloc[i_start - 1]), unit="ms", tz="UTC"))
        trough_ts = (year_start if i_end == 0 else
                     pd.Timestamp(int(g.exit_ts.iloc[i_end - 1]), unit="ms", tz="UTC"))
        out[str(int(year))] = {
            "trades": int(len(g)),
            "net_pp": round(float(g.wpnl.sum()), 2),
            "max_dd_pp": round(float(dd[i_end]), 2),
            "max_dd_peak": str(peak_ts),
            "max_dd_trough": str(trough_ts),
        }
    return out


def dd_contrib(t: pd.DataFrame) -> dict:
    d = ap.drawdown(t.wpnl.to_numpy(float), t.exit_ts.to_numpy(np.int64))
    seg = t.iloc[d["i_start"]:d["i_end"]]
    return {
        "peak": d["peak_ts"], "trough": d["trough_ts"],
        "by_symbol": {k: round(float(v), 2) for k, v in
                      seg.groupby("symbol").wpnl.sum().sort_values().items()},
        "by_config": {k: round(float(v), 2) for k, v in
                      seg.groupby("config").wpnl.sum().sort_values().items()},
    }


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_chart(days, eqs, metrics) -> None:
    W, H = 1450, 930
    left, right, top = 90, 40, 138
    PW = W - left - right
    A_top, A_h = top + 10, 510
    B_top, B_h = A_top + A_h + 92, 135
    keys = ["current_live", "baseline_policy", "market_filtered"]
    ymin = min(0.0, *(float(eqs[k].min()) for k in keys))
    ymax = max(*(float(eqs[k].max()) for k in keys))
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin, ymax = ymin - pad, ymax + pad
    n = len(days)
    x = lambda i: left + i / max(n - 1, 1) * PW
    yA = lambda v: A_top + A_h - (v - ymin) / (ymax - ymin) * A_h

    m = metrics
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{left}" y="36" font-size="22" font-weight="bold">'
        f'Текущий live-вариант: 13 пар / 19 конфигов, фильтры сильного тренда</text>',
        f'<text x="{left}" y="62" font-size="13" fill="#555">'
        f'{START.date()} .. {(END_EXCL - pd.Timedelta(minutes=1)).date()} · '
        f'fresh data 19.12.2026 · fee market 16 bps / limit 6.4 bps</text>',
        f'<text x="{left}" y="84" font-size="13" fill="#333">'
        f'Текущий live: {m["current_live"]["net_pp"]:+.2f} п.п. '
        f'(DD {m["current_live"]["max_drawdown_pp"]:.2f}, серия {m["current_live"]["max_consecutive_losses"]}) · '
        f'без фильтров: {m["baseline_policy"]["net_pp"]:+.2f} п.п. '
        f'(DD {m["baseline_policy"]["max_drawdown_pp"]:.2f}, серия {m["baseline_policy"]["max_consecutive_losses"]}) · '
        f'Δ {m["current_live"]["net_pp"] - m["baseline_policy"]["net_pp"]:+.2f} п.п.</text>',
    ]
    for k, key in enumerate(keys):
        xx = left + k * 415
        parts.append(f'<line x1="{xx}" y1="108" x2="{xx+24}" y2="108" '
                     f'stroke="{COLORS[key]}" stroke-width="3"/>')
        v = m[key]
        parts.append(f'<text x="{xx+30}" y="112" font-size="11" fill="{COLORS[key]}">'
                     f'{esc(LABELS[key])}: {v["net_pp"]:+.1f} (DD {v["max_drawdown_pp"]:.1f})</text>')

    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        yy = yA(v)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+PW}" y2="{yy:.1f}" stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{yy+5:.1f}" font-size="12" fill="#666" '
                     f'text-anchor="end">{v:.0f}</text>')
    if ymin < 0 < ymax:
        parts.append(f'<line x1="{left}" y1="{yA(0):.1f}" x2="{left+PW}" y2="{yA(0):.1f}" stroke="#999"/>')

    for key in keys:
        pts = " ".join(f"{x(i):.1f},{yA(v):.1f}" for i, v in enumerate(eqs[key].to_numpy()))
        width = 2.8 if key == "current_live" else 1.7
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[key]}" '
                     f'stroke-width="{width}" opacity="{1.0 if key == "current_live" else 0.85}"/>')

    for year in (2025, 2026):
        i = int(np.searchsorted(days.values, np.datetime64(f"{year}-01-01")))
        if 0 < i < n:
            parts.append(f'<line x1="{x(i):.1f}" y1="{A_top}" x2="{x(i):.1f}" y2="{A_top+A_h}" '
                         f'stroke="#bbb" stroke-dasharray="4,4"/>')
            parts.append(f'<text x="{x(i)+5:.1f}" y="{A_top-8}" font-size="12" fill="#888">{year}</text>')

    # bottom: delta to baseline unfiltered
    base = eqs["baseline_policy"].to_numpy()
    dkeys = ["current_live", "market_filtered"]
    dseries = {k: eqs[k].to_numpy() - base for k in dkeys}
    dmin = min(float(s.min()) for s in dseries.values())
    dmax = max(float(s.max()) for s in dseries.values())
    pad2 = (dmax - dmin) * 0.15 or 1.0
    dmin, dmax = dmin - pad2, dmax + pad2
    yB = lambda v: B_top + B_h - (v - dmin) / (dmax - dmin) * B_h
    parts.append(f'<text x="{left}" y="{B_top-10}" font-size="13" fill="#333">'
                 f'накопленная разница к «без новых фильтров», п.п.</text>')
    parts.append(f'<line x1="{left}" y1="{yB(0):.1f}" x2="{left+PW}" y2="{yB(0):.1f}" stroke="#999"/>')
    for key in dkeys:
        pts = " ".join(f"{x(i):.1f},{yB(v):.1f}" for i, v in enumerate(dseries[key]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[key]}" '
                     f'stroke-width="{2.4 if key == "current_live" else 1.5}"/>')

    parts.append("</svg>")
    svg = HERE / "hybrid_equity.svg"
    svg.write_text("\n".join(parts))
    subprocess.run(["convert", str(svg), str(HERE / "hybrid_equity.png")], check=False)
    print("wrote", svg, HERE / "hybrid_equity.png")


def main() -> None:
    variants = {
        "current_live": load("current_live"),
        "baseline_policy": load("baseline_policy"),
        "market_filtered": load("market_filtered"),
        "market_baseline": load("market_baseline"),
    }
    metrics = {k: aa.portfolio_metrics(v) for k, v in variants.items()}
    eqs = {k: equity_daily(v) for k, v in variants.items()}
    years = {k: per_year(v) for k, v in variants.items()}

    # write main live trades file
    variants["current_live"].to_csv(HERE / "hybrid_trades.csv", index=False)

    # per-pair current live vs baseline policy
    cur_pp = aa.per_pair(variants["current_live"]).set_index("symbol")
    base_pp = aa.per_pair(variants["baseline_policy"]).set_index("symbol")
    per_pair = pd.DataFrame({
        "current_net_pp": cur_pp["net_pp"], "current_max_dd_pp": cur_pp["max_dd_pp"],
        "current_max_losses": cur_pp["max_losses"],
        "baseline_net_pp": base_pp["net_pp"], "baseline_max_dd_pp": base_pp["max_dd_pp"],
        "baseline_max_losses": base_pp["max_losses"],
        "delta_net_pp": (cur_pp["net_pp"] - base_pp["net_pp"]).round(2),
    }).reset_index()
    per_pair.to_csv(HERE / "hybrid_per_pair.csv", index=False)

    # daily curves
    daily = pd.DataFrame({
        "date": eqs["current_live"].index,
        "equity_current_live": eqs["current_live"].to_numpy(),
        "equity_baseline_unfiltered": eqs["baseline_policy"].to_numpy(),
        "equity_market_filtered": eqs["market_filtered"].to_numpy(),
        "equity_market_unfiltered": eqs["market_baseline"].to_numpy(),
    })
    daily.to_csv(HERE / "hybrid_daily.csv", index=False)

    summary = {
        "updated_at": "2026-12-21",
        "period": {"start": str(START), "end": str(END_EXCL - pd.Timedelta(minutes=1)),
                   "note": "fresh data through 2026-12-19 23:59 UTC"},
        "fees_bps": {"market_per_side": 16.0, "limit_per_side": 6.4},
        "execution": {"limit_pairs": LIMIT_PAIRS, "N_ticks": 5, "T_sec": 5,
                      "market_pairs": sorted(set(variants["current_live"].symbol) -
                                             set(LIMIT_PAIRS))},
        "filters": FILTERS,
        "variants": {},
        "live_vs_baseline": {
            "delta_net_pp": round(metrics["current_live"]["net_pp"] -
                                  metrics["baseline_policy"]["net_pp"], 2),
            "delta_dd_pp": round(metrics["current_live"]["max_drawdown_pp"] -
                                 metrics["baseline_policy"]["max_drawdown_pp"], 2),
            "delta_max_losses": metrics["current_live"]["max_consecutive_losses"] -
                                metrics["baseline_policy"]["max_consecutive_losses"],
            "delta_trades": metrics["current_live"]["trades"] -
                            metrics["baseline_policy"]["trades"],
        },
    }
    for k in variants:
        m = dict(metrics[k])
        m["per_year"] = years[k]
        m["drawdown_contributors"] = dd_contrib(variants[k])
        summary["variants"][k] = m
    (HERE / "hybrid_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float))

    write_chart(eqs["current_live"].index, eqs, metrics)

    print("\nVARIANTS")
    for k, m in metrics.items():
        print(f"{k:18s} n={m['trades']:4d} net={m['net_pp']:8.2f} pf={m['pf']:.3f} "
              f"DD={m['max_drawdown_pp']:6.2f}({m['dd_year']}) "
              f"maxL={m['max_consecutive_losses']:2d} share={m['share_any_pct']:.2f}%")


if __name__ == "__main__":
    main()
