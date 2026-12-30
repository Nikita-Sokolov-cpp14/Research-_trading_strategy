#!/usr/bin/env python3
"""Proper filtered backtests for continuation-entry event-study candidates."""
from __future__ import annotations

import gc, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/coverage"))
sys.path.insert(0, str(ROOT / "modeling/BTCUSDT"))
sys.path.insert(0, str(ROOT / "modeling/trend_filter"))

from generate_portfolio import GAP, CONFIGS  # noqa: E402
from limit_model import simulate_market  # noqa: E402
import analyze_all as tfa  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
EV = pd.read_csv(HERE / "events_continuation.csv")
# candidates: negative cut group with at least 8 entries (selected before backtest)
CAND = EV[(EV.cut_n >= 8) & (EV.cut_net < 0)].copy()
COLS = ["n", "tp", "sl", "timeout", "win", "net", "dd", "max_losses"]


def metrics(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(n=0, tp=0, sl=0, timeout=0, win=0, net=0.0, dd=0.0, max_losses=0)
    x = t.sort_values("entry_ts")
    p = x.pnl_pct.to_numpy(float)
    eq = np.r_[0.0, np.cumsum(x.sort_values("exit_ts").pnl_pct.to_numpy(float))]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    for v in p:
        if v < 0:
            cur += 1; best = max(best, cur)
        else:
            cur = 0
    return dict(n=len(x), tp=int((x.exit_type == "tp").sum()),
                sl=int((x.exit_type == "sl").sum()),
                timeout=int((x.exit_type == "timeout").sum()),
                win=int((p > 0).sum()), net=round(float(p.sum()), 2),
                dd=round(dd, 2), max_losses=int(best))


def main() -> None:
    rows = []
    t0 = time.time()
    for sym in ["JUPUSDT", "OPUSDT", "DOGEUSDT"]:
        arrays, intdfs, _ = tfa.build_symbol_data(sym, [])
        gap = np.flatnonzero(np.diff(np.asarray(arrays["ts"])) > GAP * 1000)
        sigz = np.load(OUT / f"{sym}_signals.npz")
        sf_all = pd.read_csv(OUT / f"{sym}_signal_features.csv")
        for c in CONFIGS[sym]:
            cfg = c["name"]
            sf = sf_all[sf_all["config"] == cfg].set_index("ts")
            base = None
            for evrow in CAND[CAND.config == cfg].itertuples():
                if base is None:
                    s_ts = sigz[f"{cfg}_ts"]; s_dir = sigz[f"{cfg}_dir"]; s_px = sigz[f"{cfg}_px"]
                    base = simulate_market(s_ts, s_dir, s_px, arrays, gap,
                                           fee=16.0, tp=float(c["tp"]), sl=float(c["sl"]),
                                           max_hold=172_800)
                    bm = metrics(base)
                    for y in (2024, 2025, 2026):
                        by = base[pd.to_datetime(base.entry_ts, unit="ms", utc=True).dt.year == y]
                        bm[f"net_{y}"] = round(float(by.pnl_pct.sum()), 2)
                    rows.append(dict(symbol=sym, config=cfg, family="baseline", feature="",
                                     tf="", param="", threshold=np.nan, op="",
                                     **{**bm, "delta_net": 0.0, "delta_tp": 0,
                                        "base_net": bm["net"], "base_dd": bm["dd"],
                                        "base_maxL": bm["max_losses"]}))
                feature = getattr(evrow, "feature")
                vals = sf.reindex(s_ts)[feature].to_numpy(float)
                th = float(evrow.threshold); op = evrow.op
                if op == ">": mask = np.isfinite(vals) & (vals > th)
                elif op == "<": mask = np.isfinite(vals) & (vals < th)
                elif op == ">=": mask = np.isfinite(vals) & (vals >= th)
                else: raise ValueError(op)
                keep = ~mask
                t = simulate_market(s_ts[keep], s_dir[keep], s_px[keep], arrays, gap,
                                    fee=16.0, tp=float(c["tp"]), sl=float(c["sl"]),
                                    max_hold=172_800)
                fm = metrics(t)
                for y in (2024, 2025, 2026):
                    by = t[pd.to_datetime(t.entry_ts, unit="ms", utc=True).dt.year == y]
                    fm[f"net_{y}"] = round(float(by.pnl_pct.sum()), 2)
                out = dict(symbol=sym, config=cfg, family=evrow.family,
                           feature=feature, tf=evrow.tf, param=evrow.param,
                           threshold=th, op=op, **fm,
                           delta_net=round(fm["net"] - bm["net"], 2),
                           delta_tp=fm["tp"] - bm["tp"],
                           base_net=bm["net"], base_dd=bm["dd"],
                           base_maxL=bm["max_losses"])
                for y in (2024, 2025, 2026):
                    out[f"delta_{y}"] = round(fm[f"net_{y}"] - bm[f"net_{y}"], 2)
                rows.append(out)
        print(sym, "done", round(time.time() - t0, 1), "rows", len(rows), flush=True)
        del arrays, intdfs, sigz, sf_all
        gc.collect()
        shutil.rmtree(tfa.TMP_ROOT / sym, ignore_errors=True)
    bt = pd.DataFrame(rows)
    bt.to_csv(HERE / "backtests_continuation.csv", index=False)
    print("saved", HERE / "backtests_continuation.csv", bt.shape, "in", round(time.time()-t0, 1), flush=True)


if __name__ == "__main__":
    main()
