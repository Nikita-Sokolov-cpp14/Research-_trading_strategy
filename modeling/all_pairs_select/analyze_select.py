#!/usr/bin/env python3
"""Compare three portfolio policies:

  1) market-only for every pair;
  2) common split + ZRO -> N=2 (others N=10), T=5;
  3) individual per-pair choice (market or N/T) from build_grid.py.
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
sys.path.insert(0, str(ROOT / "modeling/all_pairs_select"))
import analyze_all as aa  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL = HERE.parent / "all_pairs"
TICKS = json.loads((ALL / "ticks.json").read_text())
COLORS = {"market": "#546e7a", "common": "#2e7d32", "individual": "#8e24aa"}
LABELS = {"market": "market-only", "common": "общий split + ZRO",
          "individual": "индивидуальный выбор"}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    t = df[(df.entry_ts >= aa.START_MS) & (df.exit_ts <= aa.END_MS)].copy()
    t["wpnl"] = t["weight"].astype(float) * t["pnl_pct"].astype(float)
    return t.sort_values(["exit_ts", "entry_ts"]).reset_index(drop=True)


def median_price(sym: str) -> float:
    m = pd.read_csv(HERE / "trades_market" / f"{sym}.csv")
    return float(np.median(m.signal_px))


def build_common() -> pd.DataFrame:
    all_pairs = sorted(p.stem for p in (HERE / "trades_market").glob("*.csv"))
    frames = []
    for sym in all_pairs:
        use_n2 = median_price(sym) < 1.0 or sym == "ZROUSDT"
        src = ALL / ("trades_limit_n2" if use_n2 else "trades_limit") / f"{sym}.csv"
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
    keys = ["market", "common", "individual"]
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
             f'Все 13 пар: market vs общий split+ZRO vs индивидуальный выбор</text>',
             f'<text x="{left}" y="64" font-size="13" fill="#555">'
             f'{aa.START.date()} .. {(aa.END_EXCL - pd.Timedelta(minutes=1)).date()} · '
             f'fee market 16 bps / limit 6.4 bps</text>']
    oos = HERE / "oos_results.json"
    if oos.exists():
        o = json.loads(oos.read_text())["train_2025"]
        parts.append(f'<text x="{left}" y="84" font-size="11" fill="#c62828">'
                     f'individual — in-sample (верхняя оценка); walk-forward 2026: '
                     f'individual {o["oos_2026_net"]:+.0f} vs common {o["common_2026_net"]:+.0f} '
                     f'vs market {o["market_2026_net"]:+.0f} (in-sample {o["insample_individual_2026_net"]:+.0f})</text>')
    for k, key in enumerate(keys):
        xx = left + k * 360
        parts.append(f'<line x1="{xx}" y1="108" x2="{xx+24}" y2="108" '
                     f'stroke="{COLORS[key]}" stroke-width="3"/>')
        m = metrics[key]
        parts.append(f'<text x="{xx+30}" y="112" font-size="12" fill="{COLORS[key]}">'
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
    dkeys = ["common", "individual"]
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
    svg = HERE / "equity_compare.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(HERE / "equity_compare.png")], check=False)
    print("wrote", svg, HERE / "equity_compare.png")


def main() -> None:
    market = aa.load_dir(HERE / "trades_market")
    common = build_common()
    individual = aa.load_dir(HERE / "trades_selected")

    variants = {"market": market, "common": common, "individual": individual}
    metrics = {k: aa.portfolio_metrics(v) for k, v in variants.items()}
    eqs = {k: aa.equity_daily(v) for k, v in variants.items()}
    write_chart(eqs["market"].index, eqs, metrics)

    pp = {}
    for k, v in variants.items():
        d = aa.per_pair(v)
        pp[k] = d.set_index("symbol")[["net_pp", "max_dd_pp", "max_losses", "entry_limit_pct"]]
    table = pd.concat({k: pp[k] for k in variants}, axis=1)
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table.to_csv(HERE / "comparison_per_pair.csv")

    sel = pd.read_csv(HERE / "selected.csv").set_index("symbol")
    summary = {
        "period": {"start": str(aa.START), "end": str(aa.END_EXCL - pd.Timedelta(minutes=1))},
        "min_gain_pp": 1.0,
        "variants": {k: {kk: metrics[k][kk] for kk in (
            "trades", "net_pp", "pf", "max_drawdown_pp", "dd_year",
            "max_consecutive_losses", "avg_loss_streak", "win_rate_pct",
            "share_any_pct", "mean_open", "max_open", "max_weighted_exposure")}
            for k in variants},
        "selected": sel.reset_index().to_dict(orient="records"),
    }
    (HERE / "comparison_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float))

    print("\nPORTFOLIO")
    for k in variants:
        m = metrics[k]
        print(f"{k:10s} net={m['net_pp']:+8.2f}  DD={m['max_drawdown_pp']:6.2f}  "
              f"maxL={m['max_consecutive_losses']:3d}  PF={m['pf']:.3f}  trades={m['trades']}")
    print("\nPER PAIR")
    d = pd.DataFrame({
        "name": [s.replace("USDT", "") for s in pp["market"].index],
        "market": pp["market"].net_pp.values,
        "common": pp["common"].net_pp.values,
        "individual": pp["individual"].net_pp.values,
    })
    d["sel_mode"] = [sel.loc[s, "mode"] for s in pp["market"].index]
    d["sel_N"] = [sel.loc[s, "N"] for s in pp["market"].index]
    d["sel_T"] = [sel.loc[s, "T"] for s in pp["market"].index]
    d["raw_N"] = [sel.loc[s, "raw_N"] for s in pp["market"].index]
    d["raw_T"] = [sel.loc[s, "raw_T"] for s in pp["market"].index]
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
