#!/usr/bin/env python3
"""Coverage analysis + SVG diagram for the selected working configs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN = Path("/tmp/opencode/coverage")
OUT = ROOT / "research/coverage"
DAY_MS = 86_400_000
MIN_MS = 60_000
START = int(pd.Timestamp("2024-09-01", tz="UTC").value // 1_000_000)
END = int(pd.Timestamp("2026-11-26 23:59", tz="UTC").value // 1_000_000)

COLORS = {
    "BTC_F1t3": "#f2a900", "BTC_S1": "#b8860b",
    "ETH_V5_tp7": "#627eea",
    "DOGE_R1": "#c2a633", "DOGE_S1": "#8a6d1f",
    "MNT_FL1": "#00bcd4", "MNT_RB3": "#00838f",
    "OP_FS1": "#ff5252", "OP_RS1": "#b71c1c",
    "PEPE_F1": "#4caf50",
}
SHORT = {"BTC_F1t3": "BTC·F1t3", "BTC_S1": "BTC·S1", "ETH_V5_tp7": "ETH·V5 tp7",
         "DOGE_R1": "DOGE·R1", "DOGE_S1": "DOGE·S1", "MNT_FL1": "MNT·FL1",
         "MNT_RB3": "MNT·RB3", "OP_FS1": "OP·FS1", "OP_RS1": "OP·RS1",
         "PEPE_F1": "PEPE·F1"}


def load() -> pd.DataFrame:
    frames = []
    for f in sorted(IN.glob("*_trades.csv")):
        frames.append(pd.read_csv(f))
    t = pd.concat(frames, ignore_index=True)
    t = t[(t.entry_ts >= START) & (t.entry_ts <= END)].copy()
    t["exit_ts"] = t.exit_ts.clip(upper=END)
    return t.sort_values("entry_ts").reset_index(drop=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t = load()
    t["symbol"] = t.config.str.split("_").str[0]

    # ---- minute grid of open positions -----------------------------------
    grid = np.arange(START, END, MIN_MS, dtype=np.int64)
    total_diff = np.zeros(len(grid) + 1, dtype=np.int32)
    per_config = {}
    for cfg, g in t.groupby("config"):
        diff = np.zeros(len(grid) + 1, dtype=np.int16)
        s = np.searchsorted(grid, g.entry_ts.to_numpy(), side="left")
        e = np.searchsorted(grid, g.exit_ts.to_numpy(), side="right")
        np.add.at(diff, s, 1)
        np.add.at(diff, np.minimum(e, len(grid)), -1)
        cnt = np.cumsum(diff[:-1])
        per_config[cfg] = cnt
        total_diff += diff
    count = np.cumsum(total_diff[:-1])

    minutes = len(grid)
    share = {int(k): round(float(v) / minutes * 100, 2)
             for k, v in pd.Series(count).value_counts().sort_index().items()}
    metrics = {
        "period": {"start": str(pd.Timestamp(START, unit="ms", tz="UTC")),
                   "end": str(pd.Timestamp(END, unit="ms", tz="UTC")),
                   "days": round(minutes * MIN_MS / DAY_MS, 1)},
        "overall": {
            "share_any_pct": round(float((count > 0).mean()) * 100, 2),
            "mean_open": round(float(count.mean()), 3),
            "max_open": int(count.max()),
            "minutes": int(minutes),
        },
        "share_by_count_pct": share,
        "per_config": {},
        "portfolio": {},
    }
    for cfg, g in t.groupby("config"):
        pnl = g.sort_values("exit_ts").pnl_pct.to_numpy(float)
        best = cur = 0
        for v in pnl:
            if v < 0:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        eq = np.r_[0.0, np.cumsum(pnl)]
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
        metrics["per_config"][cfg] = {
            "trades": int(len(g)),
            "share_in_position_pct": round(float(per_config[cfg].mean()) * 100, 2),
            "net_pct": round(float(pnl.sum()), 2),
            "max_dd_pct": round(dd, 2),
            "max_consec_losses": int(best),
            "avg_hold_h": round(float(g.hold_sec.mean()) / 3600, 2),
            "largest_loss_pct": round(float(pnl.min()), 2),
        }

    # ---- per-symbol coverage ---------------------------------------------
    metrics["per_symbol"] = {}
    for sym in sorted({c.split("_")[0] for c in per_config}):
        cfgs = [c for c in per_config if c.split("_")[0] == sym]
        stack = np.vstack([per_config[c] for c in cfgs])
        anypos = (stack > 0).any(axis=0)
        metrics["per_symbol"][sym] = {
            "configs": cfgs,
            "share_any_pct": round(float(anypos.mean()) * 100, 2),
            "mean_open": round(float(stack.sum(axis=0).mean()), 3),
            "max_open": int(stack.sum(axis=0).max()),
            "trades": int(t[t.symbol == sym].shape[0]),
        }

    # ---- portfolio (all trades, realized exit order) ----------------------
    p = t.sort_values("exit_ts")
    pnl = p.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(pnl)]
    peak = np.maximum.accumulate(eq)
    dd_series = peak - eq
    dd = float(dd_series.max())
    i_end = int(dd_series.argmax())
    i_start = int(np.argmax(eq[:i_end + 1]))
    best = cur = 0
    for v in pnl:
        if v < 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    metrics["portfolio"] = {
        "trades": int(len(p)),
        "net_pct": round(float(pnl.sum()), 2),
        "max_drawdown_pct": round(dd, 2),
        "dd_peak_ts": str(pd.Timestamp(int(p.exit_ts.iloc[i_start]), unit="ms", tz="UTC")),
        "dd_trough_ts": str(pd.Timestamp(int(p.exit_ts.iloc[i_end]), unit="ms", tz="UTC")),
        "max_consec_losses": int(best),
        "largest_single_loss_pct": round(float(pnl.min()), 2),
        "wins": int((pnl > 0).sum()),
        "losses": int((pnl < 0).sum()),
    }

    # ---- daily stats -------------------------------------------------------
    days = pd.date_range(pd.Timestamp(START, unit="ms", tz="UTC").floor("D"),
                         pd.Timestamp(END, unit="ms", tz="UTC").floor("D"), freq="D")
    n = len(days)
    padded = np.zeros(n * 1440, dtype=np.int64)
    padded[: min(len(count), len(padded))] = count[: len(padded)]
    arr = padded.reshape(n, 1440)
    daily = pd.DataFrame({"date": days, "max_open": arr.max(axis=1),
                          "mean_open": arr.mean(axis=1),
                          "share_any": (arr > 0).mean(axis=1) * 100})
    daily.to_csv(OUT / "coverage_daily.csv", index=False)

    # presence per config per day
    presence = {}
    for cfg, g in t.groupby("config"):
        pres = np.zeros(n, dtype=bool)
        for r in g.itertuples():
            d0 = (int(r.entry_ts) - START) // DAY_MS
            d1 = (int(r.exit_ts) - START) // DAY_MS
            pres[max(0, int(d0)): min(n, int(d1) + 1)] = True
        presence[cfg] = pres

    (OUT / "coverage_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float))
    write_svg(daily, presence, count, metrics, days)
    print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))
    print(json.dumps(metrics["portfolio"], ensure_ascii=False, indent=2))


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(daily, presence, count, metrics, days, name: str = "coverage") -> None:
    W, H = 1600, 1120
    left, right, top = 230, 40, 90
    PW = W - left - right
    n = len(days)
    x = lambda i: left + i / max(n - 1, 1) * PW
    max_open = max(int(daily.max_open.max()), 1)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{left}" y="40" font-size="24" font-weight="bold">'
             f'Покрытие сделок по времени — 10 рабочих конфигов, 6 пар</text>',
             f'<text x="{left}" y="68" font-size="14" fill="#555">'
             f'{metrics["period"]["start"][:10]} .. {metrics["period"]["end"][:10]} · '
             f'хотя бы одна позиция {metrics["overall"]["share_any_pct"]}% времени · '
             f'среднее {metrics["overall"]["mean_open"]} · максимум {metrics["overall"]["max_open"]}</text>']
    if metrics.get("note"):
        parts.append(f'<text x="{left}" y="86" font-size="13" fill="#b71c1c">'
                     f'{esc(metrics["note"])}</text>')

    # panel A: daily coverage
    A_top, A_h = top + 20, 250
    for v in range(0, max_open + 1, max(1, max_open // 4)):
        y = A_top + A_h - v / max_open * A_h
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+PW}" y2="{y:.1f}" '
                     f'stroke="#eee"/>')
        parts.append(f'<text x="{left-10}" y="{y+5:.1f}" font-size="12" fill="#666" '
                     f'text-anchor="end">{v}</text>')
    pts_max = " ".join(f"{x(i):.1f},{A_top + A_h - daily.max_open.iloc[i] / max_open * A_h:.1f}"
                       for i in range(n))
    pts_mean = " ".join(f"{x(i):.1f},{A_top + A_h - daily.mean_open.iloc[i] / max_open * A_h:.1f}"
                        for i in range(n))
    parts.append(f'<polygon points="{left},{A_top+A_h} {pts_max} {left+PW},{A_top+A_h}" '
                 f'fill="#90caf9" opacity="0.45"/>')
    parts.append(f'<polyline points="{pts_mean}" fill="none" stroke="#1565c0" stroke-width="2"/>')
    parts.append(f'<text x="{left}" y="{A_top-8}" font-size="13" fill="#1565c0">'
                 f'за день: среднее (линия) и максимум (область) одновременно открытых позиций</text>')

    # panel B: gantt
    B_top = A_top + A_h + 70
    row_h = 26
    cfgs = sorted(presence)
    for k, cfg in enumerate(cfgs):
        y = B_top + k * row_h
        parts.append(f'<text x="{left-8}" y="{y+row_h*0.7:.1f}" font-size="12" '
                     f'text-anchor="end" fill="#222">{esc(SHORT.get(cfg, cfg))}</text>')
        pres = presence[cfg]
        i = 0
        color = COLORS.get(cfg, "#777")
        while i < n:
            if not pres[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and pres[j + 1]:
                j += 1
            x0, x1 = x(i), max(x(j), x(i) + 1.2)
            parts.append(f'<rect x="{x0:.1f}" y="{y+4}" width="{max(x1-x0,1.2):.1f}" '
                         f'height="{row_h-8}" fill="{color}" opacity="0.85"/>')
            i = j + 1
    parts.append(f'<text x="{left}" y="{B_top-12}" font-size="13" fill="#333">'
                 f'присутствие позиции по конфигам (день с открытой позицией)</text>')

    # years
    for year in (2025, 2026):
        i = int(np.searchsorted(days.values, np.datetime64(f"{year}-01-01")))
        if 0 < i < n:
            parts.append(f'<line x1="{x(i):.1f}" y1="{top}" x2="{x(i):.1f}" '
                         f'y2="{H-160}" stroke="#bbb" stroke-dasharray="4,4"/>')
            parts.append(f'<text x="{x(i)+4:.1f}" y="{top-4}" font-size="12" fill="#888">{year}</text>')

    # panel C: distribution
    C_top = B_top + len(cfgs) * row_h + 80
    share = metrics["share_by_count_pct"]
    keys = sorted(int(k) for k in share)
    bw = min(90, PW / max(len(keys), 1) * 0.6)
    for k, key in enumerate(keys):
        v = share.get(key, share.get(str(key), 0.0))
        h = v / 100 * 150
        bx = left + 40 + k * (PW / max(len(keys), 1))
        parts.append(f'<rect x="{bx:.1f}" y="{C_top+160-h:.1f}" width="{bw:.1f}" '
                     f'height="{h:.1f}" fill="#42a5f5" opacity="0.8"/>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{C_top+178:.1f}" font-size="12" '
                     f'text-anchor="middle" fill="#333">{key}</text>')
        parts.append(f'<text x="{bx+bw/2:.1f}" y="{C_top+154-h:.1f}" font-size="12" '
                     f'text-anchor="middle" fill="#1565c0">{v:.1f}%</text>')
    parts.append(f'<text x="{left}" y="{C_top+20}" font-size="13" fill="#333">'
                 f'доля времени с N одновременно открытыми позициями, %</text>')
    parts.append(f'<text x="{left}" y="{C_top+205}" font-size="12" fill="#666">'
                 f'N открытых позиций</text>')
    parts.append("</svg>")
    svg = OUT / f"{name}.svg"
    svg.write_text("\n".join(parts))
    import subprocess
    subprocess.run(["convert", str(svg), str(OUT / f"{name}.png")], check=False)
    print("wrote", OUT / f"{name}.svg", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
