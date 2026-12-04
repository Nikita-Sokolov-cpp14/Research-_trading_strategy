#!/usr/bin/env python3
"""Second-stage summary: regime-aligned best variants and pair scores.

For long/short regimes only configs trading WITH the regime are considered;
flat/rebound allow both directions (regime does not imply direction).

Usage:
    PYTHONPATH=. python3 research/multi_pair/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TMP = Path("/tmp/opencode/multi_pair")
REGIMES = ["long", "short", "flat", "rebound"]


def verdict(net: float, net26: float, pos: int, wins: int, pf: float,
            n_oos: int, trades: int) -> str:
    if wins == 0 or n_oos == 0:
        return "—"
    share = pos / max(wins, 1)
    if (net > 0 and net26 > 0 and share >= 0.6 and pf >= 1.2 and
            n_oos >= 4 and trades >= 20):
        return "A"
    if net > 0 and net26 > 0 and share >= 0.5 and trades >= 10:
        return "B"
    if net > 0:
        return "C"
    return "—"


def main() -> None:
    rows = []
    for f in sorted(RES.glob("*.json")):
        d = json.loads(f.read_text())
        pair = d["pair"]
        for regime in REGIMES:
            r = d["regimes"].get(regime, {})
            tag = r.get("sel")
            if not tag:
                rows.append({"pair": pair, "regime": regime, "verdict": "skip"})
                continue
            agg_path = TMP / pair / f"{tag}_agg.csv"
            if not agg_path.exists():
                rows.append({"pair": pair, "regime": regime, "verdict": "skip"})
                continue
            a = pd.read_csv(agg_path)
            if regime in ("long", "short"):
                a = a[a.direction == regime]
            if a.empty:
                rows.append({"pair": pair, "regime": regime, "verdict": "skip",
                             "sel": tag})
                continue
            good = a[(a.net > 0) & (a.net_2026 > 0) &
                     (a.positive_windows >= 0.5 * a.windows.clip(lower=1))]
            cand = good.sort_values("net", ascending=False) if len(good) else \
                a[a.net > 0].sort_values("net", ascending=False) if (a.net > 0).any() else \
                a.sort_values("net", ascending=False)
            b = cand.iloc[0].to_dict()
            rows.append({
                "pair": pair, "regime": regime, "sel": tag,
                "sel_days": r.get("sel_days"), "oos_windows": r.get("oos_windows"),
                "oos_days": r.get("oos_days"),
                "net": b["net"], "pf": b["pf"], "dd": b["dd"],
                "trades": b["trades"], "max_losses": b["max_losses"],
                "positive_windows": b["positive_windows"], "windows": b["windows"],
                "worst_window": b["worst_window"], "net_2026": b["net_2026"],
                "direction": b["direction"], "interval_sec": b["interval_sec"],
                "window_size": b["window_size"], "sigma": b["sigma"],
                "signal_mode": b["signal_mode"], "pz_weight": b["pz_weight"],
                "intz_weight": b["intz_weight"],
                "confirm_intervals": b["confirm_intervals"],
                "take_profit": b["take_profit"], "stop_loss": b["stop_loss"],
                "verdict": verdict(float(b["net"]), float(b["net_2026"]),
                                   int(b["positive_windows"]), int(b["windows"]),
                                   float(b["pf"]), int(r.get("oos_windows", 0) or 0),
                                   int(b["trades"])),
            })
    df = pd.DataFrame(rows)
    df["cfg"] = df.apply(lambda x: (
        f"{int(x.interval_sec)}s/W{int(x.window_size)}/σ{x.sigma:g} "
        f"{x.signal_mode} p{x.pz_weight:g}i{x.intz_weight:g} "
        f"c{int(x.confirm_intervals)} TP{x.take_profit*100:g}/SL{x.stop_loss*100:g} "
        f"{x.direction}") if pd.notna(x.get("interval_sec")) else "", axis=1)
    df.to_csv(HERE / "summary_aligned.csv", index=False)

    solid = (df.verdict == "A") & (df.windows >= 4) & (df.trades >= 20)
    soft = (df.verdict == "B")
    df["pts"] = solid.astype(float) + soft.astype(float) * 0.5
    score = df.groupby("pair").pts.sum()
    score = score.sort_values(ascending=False)
    score.to_csv(HERE / "pair_scores.csv")
    print(f"rows={len(df)} verdicts:\n{df.verdict.value_counts().to_string()}")
    print("\npair scores (A=1, B=0.5):")
    print(score.round(2).to_string())
    for regime in REGIMES:
        q = df[(df.regime == regime) & (df.verdict.isin(["A", "B"]))]
        q = q.sort_values(["verdict", "net"], ascending=[True, False])
        print(f"\n=== {regime}: {len(q)} promising ===")
        print(q[["pair", "verdict", "net", "net_2026", "pf", "trades",
                 "positive_windows", "windows", "worst_window", "cfg"]].to_string(index=False))


if __name__ == "__main__":
    main()
