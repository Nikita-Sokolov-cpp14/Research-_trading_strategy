#!/usr/bin/env python3
"""Compare market vs all-N=10 vs split-N variants.

Splits:
  * price:      N=2 if median price < 1 USDT, else N=10;
  * offset:     N=2 if 10*tick/median_price > 0.06%, else N=10;
  * price_plus: price split + ZRO on N=2 (ZRO is the worst N=10 case).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/all_pairs"))
import analyze_all as aa  # noqa: E402

HERE = Path(__file__).resolve().parent
TICKS = json.loads((HERE / "ticks.json").read_text())
COLORS = {"market": "#546e7a", "n10": "#1565c0",
          "split_price": "#2e7d32", "split_plus": "#8e24aa"}
LABELS = {"market": "market (база)", "n10": "limit N=10",
          "split_price": "split: цена <1 → N=2",
          "split_plus": "split + ZRO → N=2"}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    t = df[(df.entry_ts >= aa.START_MS) & (df.exit_ts <= aa.END_MS)].copy()
    t["wpnl"] = t["weight"].astype(float) * t["pnl_pct"].astype(float)
    return t.sort_values(["exit_ts", "entry_ts"]).reset_index(drop=True)


def median_price(sym: str) -> float:
    m = pd.read_csv(HERE / "trades_market" / f"{sym}.csv")
    return float(np.median(m.signal_px))


def tick(sym: str) -> float:
    rec = TICKS[sym]
    for cat in ("linear", "spot"):
        if cat in rec and rec[cat].get("tickSize"):
            return float(rec[cat]["tickSize"])
    raise KeyError(sym)


def build_split(mapping: dict[str, int]) -> pd.DataFrame:
    frames = []
    for sym, n in sorted(mapping.items()):
        src = HERE / ("trades_limit_n2" if n == 2 else "trades_limit") / f"{sym}.csv"
        frames.append(pd.read_csv(src))
    return prepare(pd.concat(frames, ignore_index=True))


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_chart(days, eqs: dict[str, pd.Series], metrics: dict[str, dict]) -> None:
    W, H = 1400, 900
    left, right, top = 90, 40, 130
    PW = W - left - right
    A_top, A_h = top + 10, 500
    B_top, B_h = A_top + A_h + 80, 140
    keys = ["market", "n10", "split_price", "split_plus"]
    ymin = min(0.0, *(float(eqs[k].min()) for k in keys))
    ymax = max(*(float(eqs[k].max()) for k in keys))
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin, ymax = ymin - pad, ymax + pad
    n = len(days)
    x = lambda i: left + i / max(n - 1, 1) * PW
    yA = lambda v: A_top + A_h - (v - ymin) / (ymax - ymin) * A_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="38" font-size="23" font-weight="bold">'
             f'Все 13 пар: market vs N=10 vs split N=2 (дешёвые)</text>',
             f'<text x="{left}" y="64" font-size="13" fill="#555">'
             f'{aa.START.date()} .. {(aa.END_EXCL - pd.Timedelta(minutes=1)).date()} · '
             f'T=5 c · fee market 16 bps / limit 6.4 bps</text>']
    for k, key in enumerate(keys):
        xx = left + k * 300
        parts.append(f'<line x1="{xx}" y1="88" x2="{xx+24}" y2="88" '
                     f'stroke="{COLORS[key]}" stroke-width="3"/>')
        m = metrics[key]
        parts.append(f'<text x="{xx+30}" y="92" font-size="11" fill="{COLORS[key]}">'
                     f'{esc(LABELS[key])}: {m["net_pp"]:+.1f} (DD {m["max_drawdown_pp"]:.1f})</text>')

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
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[key]}" '
                     f'stroke-width="{2.6 if key != "market" else 2.0}"/>')

    for year in (2025, 2026):
        i = int(np.searchsorted(days.values, np.datetime64(f"{year}-01-01")))
        if 0 < i < n:
            parts.append(f'<line x1="{x(i):.1f}" y1="{A_top}" x2="{x(i):.1f}" y2="{A_top+A_h}" '
                         f'stroke="#bbb" stroke-dasharray="4,4"/>')
            parts.append(f'<text x="{x(i)+5:.1f}" y="{A_top-8}" font-size="12" fill="#888">{year}</text>')

    base = eqs["market"].to_numpy()
    dkeys = ["n10", "split_price", "split_plus"]
    dseries = {k: eqs[k].to_numpy() - base for k in dkeys}
    dmin = min(float(s.min()) for s in dseries.values())
    dmax = max(float(s.max()) for s in dseries.values())
    pad2 = (dmax - dmin) * 0.15 or 1.0
    dmin, dmax = dmin - pad2, dmax + pad2
    yB = lambda v: B_top + B_h - (v - dmin) / (dmax - dmin) * B_h
    parts.append(f'<text x="{left}" y="{B_top-10}" font-size="13" fill="#333">'
                 f'накопленная разница к market, п.п.</text>')
    parts.append(f'<line x1="{left}" y1="{yB(0):.1f}" x2="{left+PW}" y2="{yB(0):.1f}" stroke="#999"/>')
    for key in dkeys:
        pts = " ".join(f"{x(i):.1f},{yB(v):.1f}" for i, v in enumerate(dseries[key]))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS[key]}" stroke-width="1.8"/>')
    parts.append("</svg>")
    svg = HERE / "split_equity.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(HERE / "split_equity.png")], check=False)
    print("wrote", svg, HERE / "split_equity.png")


def main() -> None:
    all_pairs = sorted(p.stem for p in (HERE / "trades_market").glob("*.csv"))
    pmap = {s: median_price(s) for s in all_pairs}
    tmap = {s: tick(s) for s in all_pairs}

    price_n2 = {s: (2 if pmap[s] < 1.0 else 10) for s in all_pairs}
    off_n2 = {s: (2 if 10 * tmap[s] / pmap[s] * 100 > 0.06 else 10) for s in all_pairs}
    price_plus = dict(price_n2)
    price_plus["ZROUSDT"] = 2

    market = aa.load_dir(HERE / "trades_market")
    n10 = aa.load_dir(HERE / "trades_limit")
    sp = build_split(price_n2)
    so = build_split(off_n2)
    spp = build_split(price_plus)

    variants = {"market": market, "n10": n10, "split_price": sp,
                "split_off": so, "split_plus": spp}
    metrics = {k: aa.portfolio_metrics(v) for k, v in variants.items()}
    eqs = {k: aa.equity_daily(v) for k, v in variants.items()}
    write_chart(eqs["market"].index, eqs, metrics)

    pp = {}
    for k, v in variants.items():
        d = aa.per_pair(v)
        pp[k] = d.set_index("symbol")[["net_pp", "max_dd_pp", "max_losses", "entry_limit_pct"]]
    table = pd.concat({k: pp[k] for k in variants}, axis=1)
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table.to_csv(HERE / "split_per_pair.csv")

    summary = {
        "period": {"start": str(aa.START), "end": str(aa.END_EXCL - pd.Timedelta(minutes=1))},
        "T": 5,
        "price_split": price_n2,
        "offset_split": off_n2,
        "price_plus_split": price_plus,
        "median_prices": {k: round(v, 6) for k, v in pmap.items()},
        "ticks": tmap,
        "variants": {k: {kk: metrics[k][kk] for kk in (
            "trades", "net_pp", "pf", "max_drawdown_pp", "dd_year",
            "max_consecutive_losses", "avg_loss_streak", "win_rate_pct",
            "share_any_pct", "mean_open", "max_open", "max_weighted_exposure")}
            for k in variants},
    }
    (HERE / "split_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float))

    print("price split N=2:", [s for s, n in price_n2.items() if n == 2])
    print("offset split N=2:", [s for s, n in off_n2.items() if n == 2])
    print("price+ZRO N=2:", [s for s, n in price_plus.items() if n == 2])
    print("\nPORTFOLIO")
    for k in variants:
        m = metrics[k]
        print(f"{k:12s} net={m['net_pp']:+8.2f}  DD={m['max_drawdown_pp']:6.2f}  "
              f"maxL={m['max_consecutive_losses']:3d}  PF={m['pf']:.3f}  trades={m['trades']}")
    print("\nPER PAIR (net)")
    d = pd.DataFrame({
        "name": [s.replace("USDT", "") for s in pp["market"].index],
        "market": pp["market"].net_pp.values,
        "n10": pp["n10"].net_pp.values,
        "split_price": pp["split_price"].net_pp.values,
        "split_plus": pp["split_plus"].net_pp.values,
        "split_off": pp["split_off"].net_pp.values,
    })
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
