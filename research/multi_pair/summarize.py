#!/usr/bin/env python3
"""Aggregate per-pair screening JSONs into CSV tables.

Usage:
    PYTHONPATH=. python3 research/multi_pair/summarize.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REGIMES = ["long", "short", "flat", "rebound"]


def verdict(net: float, net26: float, pos: int, wins: int, pf: float, n_oos: int) -> str:
    if wins == 0 or n_oos == 0:
        return "—"
    share = pos / max(wins, 1)
    if net > 0 and net26 > 0 and share >= 0.6 and pf >= 1.2 and n_oos >= 4:
        return "A"
    if net > 0 and net26 > 0 and share >= 0.5:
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
            if "best_stable" not in r:
                rows.append({"pair": pair, "regime": regime, "verdict": "skip",
                             "skip": r.get("skip", "")})
                continue
            b = r["best_stable"]
            b26 = r.get("best_2026", {})
            rows.append({
                "pair": pair, "regime": regime,
                "sel": r.get("sel"), "sel_days": r.get("sel_days"),
                "oos_windows": r.get("oos_windows"), "oos_days": r.get("oos_days"),
                "wf_test_net": r.get("wf_test_net"),
                "net": b.get("net"), "pf": b.get("pf"), "dd": b.get("dd"),
                "max_losses": b.get("max_losses"), "trades": b.get("trades"),
                "positive_windows": b.get("positive_windows"),
                "windows": b.get("windows"), "worst_window": b.get("worst_window"),
                "net_2026": b.get("net_2026"),
                "net_2026_best": b26.get("net_2026"),
                "cfg": (f"{b.get('interval_sec')}s/W{b.get('window_size')}/"
                        f"σ{b.get('sigma')} {b.get('signal_mode')} "
                        f"p{b.get('pz_weight')}i{b.get('intz_weight')} "
                        f"c{b.get('confirm_intervals')} "
                        f"TP{round(float(b.get('take_profit', 0)) * 100, 2)}/ "
                        f"SL{round(float(b.get('stop_loss', 0)) * 100, 2)} "
                        f"{b.get('direction')}"),
                "verdict": verdict(float(b.get("net", 0)), float(b.get("net_2026", 0)),
                                   int(b.get("positive_windows", 0)),
                                   int(b.get("windows", 0)),
                                   float(b.get("pf", 0)),
                                   int(r.get("oos_windows", 0) or 0)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "summary.csv", index=False)
    print(f"pairs={df.pair.nunique()} rows={len(df)}")
    print(df.verdict.value_counts().to_string())
    if not df.empty:
        piv = df.pivot_table(index="pair", columns="regime", values="net", aggfunc="first")
        print("\nbest OOS net by regime:")
        print(piv.round(2).to_string())
        piv26 = df.pivot_table(index="pair", columns="regime", values="net_2026", aggfunc="first")
        print("\n2026 net by regime:")
        print(piv26.round(2).to_string())


if __name__ == "__main__":
    main()
