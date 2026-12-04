#!/usr/bin/env python3
"""Build daily bars and ema_20_100_c3 regimes for every pair.

Usage:
    PYTHONPATH=. python3 research/multi_pair/build_regimes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import regime_lib  # noqa: E402
from common import PAIRS, daily_bars, load_pair  # noqa: E402

OUT = HERE / "regimes"
OUT.mkdir(parents=True, exist_ok=True)
VARIANT = "ema_20_100_c3"


def main() -> None:
    rows = []
    for pair in PAIRS:
        try:
            df = load_pair(pair)
            d = daily_bars(df)
            d0 = regime_lib.add_features(d)
            r = regime_lib.add_regimes(d0, VARIANT)
            periods = regime_lib.build_periods(r, VARIANT)
            if periods.empty:
                continue
            periods.to_csv(OUT / f"{pair}_periods.csv", index=False)
            r[["date", "open", "high", "low", "close", "vol", "warmup",
               "regime_close", "regime"]].to_csv(OUT / f"{pair}_daily_regimes.csv", index=False)
            s = regime_lib.summary(r, periods, VARIANT)
            for reg in ("long", "short", "flat", "rebound"):
                p = periods[periods.regime == reg]
                rows.append({
                    "pair": pair, "regime": reg,
                    "periods": int(len(p)),
                    "days": int(p.duration_days.sum()) if len(p) else 0,
                    "longest_days": int(p.duration_days.max()) if len(p) else 0,
                })
            rows.append({"pair": pair, "regime": "ALL", "periods": len(periods),
                         "days": int(periods.duration_days.sum()),
                         "longest_days": int(periods.duration_days.max())})
            print(f"{pair}: {len(d)} days, {len(periods)} periods", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {pair}: {exc}", flush=True)

    s = pd.DataFrame(rows)
    s.to_csv(OUT / "regime_stats.csv", index=False)
    print(s.pivot(index="pair", columns="regime", values="longest_days").to_string())


if __name__ == "__main__":
    main()
