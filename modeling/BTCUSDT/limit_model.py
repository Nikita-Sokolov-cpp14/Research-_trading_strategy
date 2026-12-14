#!/usr/bin/env python3
"""Market vs limit-order simulation for the BTCUSDT working configs.

Baseline: market entry + market exit, fee 16 bps per side (the current model).
Limit model:
  * entry: limit at `signal_price -/+ N * tick`, wait T seconds;
    if not filled -> market order at the last 1s close inside the wait;
  * TP exit: limit at the TP threshold, wait T seconds;
    if not filled -> market close at the last 1s close inside the wait;
  * SL / timeout / gap: market order, fee 16 bps.

Limit fee = 16 / 2.5 = 6.4 bps per side.
BTCUSDT Bybit tick size = 0.1 USDT (checked via API).

Usage:
  PYTHONPATH=. python3 modeling/BTCUSDT/limit_model.py baseline
  PYTHONPATH=. python3 modeling/BTCUSDT/limit_model.py sweep --N 10 --T 2,3,5,10,30,60
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path("/tmp/opencode/modeling_btc")
OUT = Path(__file__).resolve().parent
FEE_MARKET = 16.0
FEE_LIMIT = 16.0 / 2.5
TICK = 0.1
GAP_SEC = 3600
MAX_HOLD = 172800
TP = 0.03
SL = 0.0075

CONFIGS = ("BTC_F1t3", "BTC_S1")

TRADE_COLS = [
    "signal_ts", "entry_ts", "exit_ts", "direction",
    "signal_px", "entry_px", "exit_px", "pnl_pct", "entry_type",
    "exit_type", "hold_sec", "limit_px", "entry_fee_bps", "exit_fee_bps",
]


def load_all():
    arrays = {k: np.load(CACHE / f"{k}.npy", mmap_mode="r")
              for k in ("ts", "high", "low", "close")}
    sig = np.load(CACHE / "signals.npz")
    signals = {name: (sig[f"{name}_ts"], sig[f"{name}_dir"], sig[f"{name}_px"])
               for name in CONFIGS}
    gap_pos = np.flatnonzero(np.diff(arrays["ts"]) > GAP_SEC * 1000)
    return arrays, signals, gap_pos


def _exit_thresholds(entry_px: float, direction: int, tp: float, sl: float):
    if direction == 1:
        return entry_px * (1.0 + tp), entry_px * (1.0 - sl)
    return entry_px * (1.0 - tp), entry_px * (1.0 + sl)


def simulate_market(sig_ts, sig_dir, sig_px, arrays, gap_pos, fee=FEE_MARKET,
                    tp=TP, sl=SL, max_hold=MAX_HOLD):
    """Reference simulator, equivalent to pfd_optimizer.backtest.run_backtest."""
    ts1 = arrays["ts"]; high1 = arrays["high"]; low1 = arrays["low"]; close1 = arrays["close"]
    n1 = len(ts1)
    rows = []
    last_exit = -1
    for j in range(len(sig_ts)):
        direction = int(sig_dir[j])
        if direction == 0:
            continue
        e_ts = int(sig_ts[j])
        if e_ts < last_exit:
            continue
        e_px = float(sig_px[j])
        if not np.isfinite(e_px) or e_px <= 0:
            continue
        e0 = int(np.searchsorted(ts1, e_ts, side="right"))
        hold_end = e_ts + max_hold * 1000
        e1 = int(np.searchsorted(ts1, hold_end, side="right"))
        e1 = min(e1, n1)
        if e0 >= e1:
            exit_ts, exit_px, reason, hold = e_ts, e_px, "timeout", 0
        else:
            h = high1[e0:e1]; l = low1[e0:e1]
            tp_thr, sl_thr = _exit_thresholds(e_px, direction, tp, sl)
            tp_hits = (h >= tp_thr) if direction == 1 else (l <= tp_thr)
            sl_hits = (l <= sl_thr) if direction == 1 else (h >= sl_thr)
            i_tp = int(np.argmax(tp_hits))
            if not tp_hits[i_tp]:
                i_tp = -1
            i_sl = int(np.argmax(sl_hits))
            if not sl_hits[i_sl]:
                i_sl = -1
            if i_tp < 0 and i_sl < 0:
                last = e1 - 1
                exit_px = float(close1[last])
                exit_ts = min(hold_end, int(ts1[last]) + 1000)
                reason = "timeout"
            elif i_sl < 0:
                k = e0 + i_tp
                exit_ts, exit_px, reason = int(ts1[k]), tp_thr, "tp"
            elif i_tp < 0:
                k = e0 + i_sl
                exit_ts, exit_px, reason = int(ts1[k]), sl_thr, "sl"
            elif i_sl < i_tp:
                k = e0 + i_sl
                exit_ts, exit_px, reason = int(ts1[k]), sl_thr, "sl"
            elif i_tp < i_sl:
                k = e0 + i_tp
                exit_ts, exit_px, reason = int(ts1[k]), tp_thr, "tp"
            else:
                k = e0 + i_tp
                exit_ts, exit_px, reason = int(ts1[k]), sl_thr, "sl"
            hold = max(0, (exit_ts - e_ts) // 1000)
            pos = int(np.searchsorted(gap_pos, e0, side="left"))
            if pos < len(gap_pos):
                g = int(gap_pos[pos])
                if g < e1:
                    gap_ts = int(ts1[g]) + 1000
                    if gap_ts < exit_ts:
                        exit_ts, exit_px, reason = gap_ts, float(close1[g]), "gap"
                        hold = max(0, (exit_ts - e_ts) // 1000)
        pnl = (direction * (exit_px / e_px - 1.0) - 2.0 * fee / 10000.0) * 100.0
        rows.append(dict(signal_ts=e_ts, entry_ts=e_ts, exit_ts=exit_ts,
                         direction=direction, signal_px=e_px, entry_px=e_px,
                         exit_px=exit_px, pnl_pct=pnl, entry_type="market",
                         exit_type=reason, hold_sec=hold,
                         limit_px=np.nan, entry_fee_bps=fee, exit_fee_bps=fee))
        last_exit = exit_ts
    return pd.DataFrame(rows, columns=TRADE_COLS)


def simulate_limit(sig_ts, sig_dir, sig_px, arrays, gap_pos, T: int, N: int,
                   fee_market=FEE_MARKET, fee_limit=FEE_LIMIT, tick=TICK,
                   tp=TP, sl=SL, max_hold=MAX_HOLD,
                   use_entry_limit: bool = True, use_tp_limit: bool = True):
    """Limit entry + limit TP exit, with market fallback after T seconds."""
    ts1 = arrays["ts"]; high1 = arrays["high"]; low1 = arrays["low"]; close1 = arrays["close"]
    n1 = len(ts1)
    offset = N * tick
    rows = []
    last_exit = -1
    for j in range(len(sig_ts)):
        direction = int(sig_dir[j])
        if direction == 0:
            continue
        sig_ts_j = int(sig_ts[j])
        if sig_ts_j < last_exit:
            continue
        sig_px_j = float(sig_px[j])
        if not np.isfinite(sig_px_j) or sig_px_j <= 0:
            continue

        # ---- entry ------------------------------------------------------
        limit_px = sig_px_j - offset if direction == 1 else sig_px_j + offset
        if not use_entry_limit:
            entry_ts = sig_ts_j
            entry_px = sig_px_j
            entry_type = "market"
            entry_fee = fee_market
        else:
            t0 = int(np.searchsorted(ts1, sig_ts_j, side="right"))
            t1 = int(np.searchsorted(ts1, sig_ts_j + T * 1000, side="right"))
            t1 = min(t1, n1)
            if t0 >= t1:
                continue  # no data inside the wait window
            h = high1[t0:t1]; l = low1[t0:t1]
            filled = (l <= limit_px) if direction == 1 else (h >= limit_px)
            if filled.any():
                k = t0 + int(np.argmax(filled))
                entry_ts = int(ts1[k])
                entry_px = float(limit_px)
                entry_type = "limit"
                entry_fee = fee_limit
            else:
                k = t1 - 1
                entry_ts = int(ts1[k])
                entry_px = float(close1[k])
                entry_type = "market"
                entry_fee = fee_market

        # ---- exit -------------------------------------------------------
        e0 = int(np.searchsorted(ts1, entry_ts, side="right"))
        hold_end = entry_ts + max_hold * 1000
        e1 = int(np.searchsorted(ts1, hold_end, side="right"))
        e1 = min(e1, n1)
        if e0 >= e1:
            exit_ts, exit_px, exit_type, exit_fee, hold = entry_ts, entry_px, "timeout", fee_market, 0
        else:
            hh = high1[e0:e1]; ll = low1[e0:e1]
            tp_thr, sl_thr = _exit_thresholds(entry_px, direction, tp, sl)
            tp_hits = (hh >= tp_thr) if direction == 1 else (ll <= tp_thr)
            sl_hits = (ll <= sl_thr) if direction == 1 else (hh >= sl_thr)
            i_tp = int(np.argmax(tp_hits))
            if not tp_hits[i_tp]:
                i_tp = -1
            i_sl = int(np.argmax(sl_hits))
            if not sl_hits[i_sl]:
                i_sl = -1

            def tp_exit():
                if i_tp < 0:
                    return None
                k = e0 + i_tp
                trigger_ts = int(ts1[k])
                if not use_tp_limit:
                    return trigger_ts, float(tp_thr), "tp", fee_market
                u0 = k + 1
                u1 = int(np.searchsorted(ts1, trigger_ts + T * 1000, side="right"))
                u1 = min(u1, n1)
                if u0 < u1:
                    h2 = high1[u0:u1]; l2 = low1[u0:u1]
                    fill = (h2 >= tp_thr) if direction == 1 else (l2 <= tp_thr)
                    if fill.any():
                        m = u0 + int(np.argmax(fill))
                        return int(ts1[m]), float(tp_thr), "tp_limit", fee_limit
                    m = u1 - 1
                    return int(ts1[m]), float(close1[m]), "tp_market", fee_market
                # no forward data: assume the limit fills at TP
                return trigger_ts, float(tp_thr), "tp_limit", fee_limit

            if i_tp < 0 and i_sl < 0:
                last = e1 - 1
                exit_ts = min(hold_end, int(ts1[last]) + 1000)
                exit_px = float(close1[last])
                exit_type, exit_fee = "timeout", fee_market
            elif i_sl < 0:
                exit_ts, exit_px, exit_type, exit_fee = tp_exit()
            elif i_tp < 0:
                k = e0 + i_sl
                exit_ts, exit_px, exit_type, exit_fee = int(ts1[k]), float(sl_thr), "sl", fee_market
            elif i_sl < i_tp:
                k = e0 + i_sl
                exit_ts, exit_px, exit_type, exit_fee = int(ts1[k]), float(sl_thr), "sl", fee_market
            elif i_tp < i_sl:
                exit_ts, exit_px, exit_type, exit_fee = tp_exit()
            else:
                # same bar: conservative -> SL first
                k = e0 + i_tp
                exit_ts, exit_px, exit_type, exit_fee = int(ts1[k]), float(sl_thr), "sl", fee_market

            hold = max(0, (exit_ts - entry_ts) // 1000)
            pos = int(np.searchsorted(gap_pos, e0, side="left"))
            if pos < len(gap_pos):
                g = int(gap_pos[pos])
                if g < e1:
                    gap_ts = int(ts1[g]) + 1000
                    if gap_ts < exit_ts:
                        exit_ts, exit_px, exit_type, exit_fee = gap_ts, float(close1[g]), "gap", fee_market
                        hold = max(0, (exit_ts - entry_ts) // 1000)

        pnl = (direction * (exit_px / entry_px - 1.0)
               - (entry_fee + exit_fee) / 10000.0) * 100.0
        rows.append(dict(signal_ts=sig_ts_j, entry_ts=entry_ts, exit_ts=exit_ts,
                         direction=direction, signal_px=sig_px_j, entry_px=entry_px,
                         exit_px=exit_px, pnl_pct=pnl, entry_type=entry_type,
                         exit_type=exit_type, hold_sec=hold, limit_px=float(limit_px),
                         entry_fee_bps=entry_fee, exit_fee_bps=exit_fee))
        last_exit = exit_ts
    return pd.DataFrame(rows, columns=TRADE_COLS)


def summarize(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(trades=0, net=0.0, pf=0.0, dd=0.0, max_losses=0,
                    avg_loss_streak=0.0, win_rate=0.0, avg_hold_h=0.0,
                    entry_limit_pct=0.0, tp_limit_pct=0.0)
    pnl = t.sort_values("exit_ts").pnl_pct.to_numpy(float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    gp = wins.sum() if len(wins) else 0.0
    gl = -losses.sum() if len(losses) else 0.0
    eq = np.r_[0.0, np.cumsum(pnl)]
    dd = float(np.max(np.maximum.accumulate(eq) - eq))
    best = cur = 0
    lengths = []
    for v in pnl:
        if v < 0:
            cur += 1
        else:
            if cur:
                lengths.append(cur)
            cur = 0
    if cur:
        lengths.append(cur)
    best = max(lengths) if lengths else 0
    tp = t[t.exit_type.isin(["tp", "tp_limit", "tp_market"])]
    return dict(
        trades=int(len(t)), net=round(float(pnl.sum()), 2),
        pf=round(float(gp / gl if gl > 1e-9 else (999.0 if gp > 0 else 0.0)), 3),
        dd=round(dd, 2), max_losses=int(best),
        avg_loss_streak=round(float(np.mean(lengths)) if lengths else 0.0, 2),
        win_rate=round(float((pnl > 0).mean() * 100), 2),
        avg_hold_h=round(float(t.hold_sec.mean() / 3600), 2),
        entry_limit_pct=round(float((t.entry_type == "limit").mean() * 100), 2),
        tp_limit_pct=round(float((tp.exit_type == "tp_limit").mean() * 100) if len(tp) else 0.0, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "sweep", "n_sweep"])
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--T", default="2,3,4,5,6,8,10,15,20,30,45,60,90,120,180,300,600,1800,3600")
    args = ap.parse_args()

    arrays, signals, gap_pos = load_all()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.mode == "baseline":
        all_rows, summary = [], {}
        for name in CONFIGS:
            ts, dr, px = signals[name]
            t = simulate_market(ts, dr, px, arrays, gap_pos)
            t.insert(0, "config", name)
            t.to_csv(OUT / f"trades_market_{name}.csv", index=False)
            summary[name] = summarize(t)
            all_rows.append(t)
        comb = pd.concat(all_rows, ignore_index=True)
        comb.to_csv(OUT / "trades_market_all.csv", index=False)
        summary["combined"] = summarize(comb)
        (OUT / "summary_market.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    grid = [int(x) for x in str(args.T).split(",") if x]
    rows = []
    for T in grid:
        row = {"N": args.N, "T": T}
        all_t = []
        for name in CONFIGS:
            ts, dr, px = signals[name]
            t = simulate_limit(ts, dr, px, arrays, gap_pos, T=T, N=args.N)
            t.insert(0, "config", name)
            s = summarize(t)
            row.update({f"{name}_{k}": v for k, v in s.items()})
            all_t.append(t)
        comb = pd.concat(all_t, ignore_index=True)
        s = summarize(comb)
        row.update({f"ALL_{k}": v for k, v in s.items()})
        rows.append(row)
        print(f"T={T:>4}s  all_net={s['net']:+.2f}  trades={s['trades']}  "
              f"entry_limit={s['entry_limit_pct']:.1f}%", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"sweep_N{args.N}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
