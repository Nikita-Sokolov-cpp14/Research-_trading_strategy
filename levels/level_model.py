#!/usr/bin/env python3
"""Каузальная модель горизонтальных уровней по 15m-барам.

Идея:
1. Уровень рождается из подтверждённого фрактального пивота (high/low) и
   представляет собой зону [center - width/2, center + width/2]. Ширина задаётся
   в долях цены и ограничена сверху 1%.
2. Уровень «живёт» во времени. Касания/отскоки, ложные пробои и длительное
   топтание рядом усиливают его; пробои в обе стороны и рваные колебания
   вокруг зоны инвалидируют.
3. Событие-отскок ( rejection ) фиксируется на закрытии бара: для long цена
   входит в зону/прокалывает её, но закрывается выше верхней границы; для short
   — наоборот. Сигнал доступен только на закрытии этого бара (без lookahead).
4. Для каждого события считаются признаки: число касаний, ложные пробои,
   dwell (сколько баров цена была рядом), объём к медиане, дивергенция
   цена/CVD, сила уровня и число пробоев.

Модуль не торгует и не знает про TP/SL — он только генерирует таблицу событий.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BAR_MS = 15 * 60 * 1000


@dataclass(frozen=True)
class LevelConfig:
    """Параметры детектора уровней и событий-отскоков."""

    width_pct: float = 0.004          # полная толщина зоны, доля цены (<= 0.01)
    pivot_len: int = 4                # фрактал: k баров слева и справа
    merge_half_widths: float = 0.50   # новый пивот сливается, если центры ближе этого*width
    touch_cooldown_bars: int = 3      # не считать повторные касания чаще, чем раз в N баров
    near_margin_widths: float = 1.0   # зона «около уровня» = зона + N толщин с каждой стороны
    max_idle_bars: int = 90 * 96      # удалить уровень, если его не касались 90 дней
    invalidation: str = "both2_whipsaw"  # none | both2 | both2_whipsaw
    whipsaw_window_bars: int = 64     # окно для подсчёта «рваных» пробоев
    max_breaks_window: int = 3        # столько пробоев в окне -> инвалидация
    div_lookback: int = 16            # окно поиска предыдущего экстремума для дивергенции
    vol_lookback: int = 96            # медиана объёма за предыдущие 96 баров (сутки)
    # Веса формулы силы уровня (интерпретируемые, не подбираются в сетке).
    touch_bonus: float = 0.75
    false_break_bonus: float = 0.75
    dwell_bonus: float = 0.20
    vol_bonus: float = 0.35
    div_bonus: float = 0.75

    def validate(self) -> None:
        if not (0 < self.width_pct <= 0.01):
            raise ValueError("width_pct должна быть в (0, 0.01] — толщина не более 1%")
        if self.pivot_len < 1:
            raise ValueError("pivot_len >= 1")
        if self.invalidation not in ("none", "both2", "both2_whipsaw"):
            raise ValueError(f"Неизвестный invalidation: {self.invalidation}")


class _Level:
    __slots__ = (
        "level_id", "center", "lower", "upper", "width_px", "width_pct",
        "created_idx", "created_ts", "pivot_kind", "anchor_count",
        "touch_count", "last_bounce_idx", "last_touch_idx", "false_breaks",
        "break_up", "break_down", "last_outside_side", "break_events",
        "near_streak", "invalidated", "invalid_reason", "end_idx",
    )

    def __init__(
        self,
        level_id: int,
        center: float,
        width_pct: float,
        created_idx: int,
        created_ts: int,
        pivot_kind: str,
        current_side: int,
    ) -> None:
        self.level_id = level_id
        self.center = float(center)
        self.width_pct = float(width_pct)
        self.width_px = self.center * self.width_pct
        self.lower = self.center - 0.5 * self.width_px
        self.upper = self.center + 0.5 * self.width_px
        self.created_idx = int(created_idx)
        self.created_ts = int(created_ts)
        self.pivot_kind = pivot_kind
        self.anchor_count = 1
        self.touch_count = 1
        self.last_bounce_idx = -10**9
        self.last_touch_idx = int(created_idx)
        self.false_breaks = 0
        self.break_up = 0
        self.break_down = 0
        self.last_outside_side = int(current_side)
        self.break_events: list[int] = []
        self.near_streak = 1
        self.invalidated = False
        self.invalid_reason = ""
        self.end_idx = -1

    def diagnostics(self) -> dict[str, Any]:
        return {
            "level_id": self.level_id,
            "center": self.center,
            "lower": self.lower,
            "upper": self.upper,
            "width_pct": self.width_pct,
            "created_idx": self.created_idx,
            "created_ts": self.created_ts,
            "pivot_kind": self.pivot_kind,
            "anchor_count": self.anchor_count,
            "touch_count": self.touch_count,
            "false_breaks": self.false_breaks,
            "break_up": self.break_up,
            "break_down": self.break_down,
            "invalidated": self.invalidated,
            "invalid_reason": self.invalid_reason,
            "end_idx": self.end_idx if self.end_idx >= 0 else None,
        }


def _find_pivots(high: np.ndarray, low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Фрактальные пивоты: слева строго, справа нестрого (один пивот на плато)."""
    n = len(high)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    if n < 2 * k + 1:
        return ph, pl
    for i in range(k, n - k):
        win_h_l = high[i - k:i]
        win_h_r = high[i + 1:i + k + 1]
        # плато: слева строго больше, справа >=
        if high[i] > win_h_l.max(initial=-np.inf) and high[i] >= win_h_r.max(initial=-np.inf):
            ph[i] = True
        win_l_l = low[i - k:i]
        win_l_r = low[i + 1:i + k + 1]
        if low[i] < win_l_l.min(initial=np.inf) and low[i] <= win_l_r.min(initial=np.inf):
            pl[i] = True
    return ph, pl


def _prepare_context(
    bars: pd.DataFrame,
    cfg: LevelConfig,
) -> dict[str, np.ndarray]:
    close = bars["close"].to_numpy(dtype=np.float64)
    high = bars["high"].to_numpy(dtype=np.float64)
    low = bars["low"].to_numpy(dtype=np.float64)
    open_ = bars["open"].to_numpy(dtype=np.float64)
    vol = bars["vol"].to_numpy(dtype=np.float64)
    buy = bars["buy_vol"].to_numpy(dtype=np.float64)
    sell = bars["sell_vol"].to_numpy(dtype=np.float64)
    ts = bars["ts"].to_numpy(dtype=np.int64)
    n = len(bars)

    # CVD — кумулятивный дисбаланс покупателей/продавцов (base volume).
    cvd = np.cumsum(buy - sell, dtype=np.float64)

    # Объём текущего бара к медиане предыдущих vol_lookback баров (без текущего).
    med = (
        pd.Series(vol)
        .shift(1)
        .rolling(cfg.vol_lookback, min_periods=min(20, cfg.vol_lookback))
        .median()
        .to_numpy(dtype=np.float64)
    )
    vol_ratio = np.divide(vol, med, out=np.ones(n, dtype=np.float64), where=np.isfinite(med) & (med > 0))
    vol_ratio = np.where(np.isfinite(vol_ratio), vol_ratio, 1.0)

    # Средний объём в окне дивергенции (без текущего бара) — масштаб CVD-разницы.
    vol_ma_div = (
        pd.Series(vol)
        .shift(1)
        .rolling(cfg.div_lookback, min_periods=3)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    scale_div = vol_ma_div * np.sqrt(float(max(cfg.div_lookback, 1)))
    scale_div = np.where(np.isfinite(scale_div) & (scale_div > 0), scale_div, np.nan)

    # Индекс минимума low / максимума high в предыдущих div_lookback барах.
    prev_min_idx = np.full(n, -1, dtype=np.int64)
    prev_max_idx = np.full(n, -1, dtype=np.int64)
    D = int(cfg.div_lookback)
    for i in range(1, n):
        a = max(0, i - D)
        if i - a >= 2:
            prev_min_idx[i] = a + int(np.argmin(low[a:i]))
            prev_max_idx[i] = a + int(np.argmax(high[a:i]))

    return {
        "ts": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "vol": vol,
        "vol_ratio": vol_ratio,
        "cvd": cvd,
        "scale_div": scale_div,
        "prev_min_idx": prev_min_idx,
        "prev_max_idx": prev_max_idx,
    }


def _divergence_alignment(
    i: int,
    side: int,
    ctx: dict[str, np.ndarray],
) -> float:
    """Дивергенция цена/CVD в направлении отскока.

    +1: новая цена-экстремум НЕ подтверждена CVD (разворот в сторону отскока).
    -1: CVD подтверждает пробой экстремума (против отскока).
     0: нового экстремума нет / окно ещё не готово.
    """
    high = ctx["high"]
    low = ctx["low"]
    cvd = ctx["cvd"]
    scale = ctx["scale_div"][i]
    if not np.isfinite(scale) or scale <= 0:
        return 0.0
    if side == 1:
        j = int(ctx["prev_min_idx"][i])
        if j < 0 or not (low[i] < low[j]):
            return 0.0
        diff = (cvd[i] - cvd[j]) / scale
        sign = 1.0 if diff > 0 else -1.0
    else:
        j = int(ctx["prev_max_idx"][i])
        if j < 0 or not (high[i] > high[j]):
            return 0.0
        diff = (cvd[i] - cvd[j]) / scale
        # Для resistance: цена выше, а CVD ниже -> медвежья дивергенция (+).
        sign = -1.0 if diff < 0 else 1.0
    return float(sign * np.tanh(abs(float(diff))))


def detect_levels(
    bars: pd.DataFrame,
    cfg: LevelConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Прогоняет каузальный автомат уровней по 15m-барам.

    Возвращает ``(events, levels, summary)``.
    ``events`` — все отскоки (до фильтрации по min_touches/strength и т.п.).
    """
    cfg = cfg or LevelConfig()
    cfg.validate()
    if bars.empty:
        raise ValueError("Пустые бары")
    if not bars["ts"].is_monotonic_increasing:
        bars = bars.sort_values("ts").reset_index(drop=True)

    ctx = _prepare_context(bars, cfg)
    ts = ctx["ts"]
    open_ = ctx["open"]
    high = ctx["high"]
    low = ctx["low"]
    close = ctx["close"]
    vol_ratio = ctx["vol_ratio"]
    n = len(bars)
    pivot_high, pivot_low = _find_pivots(high, low, int(cfg.pivot_len))
    k = int(cfg.pivot_len)

    active: list[_Level] = []
    all_levels: list[_Level] = []
    events: list[dict[str, Any]] = []
    next_level_id = 0

    for i in range(n):
        if i > 0:
            prev_close = close[i - 1]
        else:
            prev_close = open_[i]
        hi = high[i]
        lo = low[i]
        cl = close[i]
        op = open_[i]

        # 1) Обновляем/проверяем активные уровни (только созданные на прошлых барах).
        still_active: list[_Level] = []
        for lvl in active:
            w = lvl.width_px
            near_margin = cfg.near_margin_widths * w
            near = (lo <= lvl.upper + near_margin) and (hi >= lvl.lower - near_margin)
            if near:
                lvl.near_streak += 1
            else:
                lvl.near_streak = 0

            touched = (lo <= lvl.upper) and (hi >= lvl.lower)
            if touched:
                lvl.last_touch_idx = i

            # Кандидат на отскок (long — от поддержки, short — от сопротивления).
            long_rej = (
                (lo <= lvl.upper)
                and (cl > lvl.upper)
                and (prev_close > lvl.lower)
            )
            short_rej = (
                (hi >= lvl.lower)
                and (cl < lvl.lower)
                and (prev_close < lvl.upper)
            )
            staged: dict[str, Any] | None = None
            if (long_rej or short_rej) and (i - lvl.last_bounce_idx > cfg.touch_cooldown_bars):
                side = 1 if long_rej else -1
                false_break = (lo < lvl.lower) if side == 1 else (hi > lvl.upper)
                touch_count_new = lvl.touch_count + 1
                false_breaks_new = lvl.false_breaks + (1 if false_break else 0)
                dwell = int(lvl.near_streak)
                div_align = _divergence_alignment(i, side, ctx)
                vol_r = float(vol_ratio[i])
                strength = (
                    1.0
                    + cfg.touch_bonus * max(0, touch_count_new - 1)
                    + cfg.false_break_bonus * false_breaks_new
                    + cfg.dwell_bonus * np.log1p(max(0, dwell - 1))
                    + cfg.vol_bonus * min(np.log1p(max(vol_r, 0.0)), 2.0)
                    + cfg.div_bonus * div_align
                )
                body_ok = (cl > op) if side == 1 else (cl < op)
                strict_approach = (prev_close > lvl.upper) if side == 1 else (prev_close < lvl.lower)
                if side == 1:
                    penetration = max(0.0, (lvl.upper - lo) / max(w, 1e-12))
                else:
                    penetration = max(0.0, (hi - lvl.lower) / max(w, 1e-12))
                staged = {
                    "bar_idx": i,
                    "signal_ts": int(ts[i]),
                    "entry_ts": int(ts[i]) + BAR_MS,
                    "side": side,
                    "entry_price": float(cl),
                    "level_id": lvl.level_id,
                    "level_center": lvl.center,
                    "level_lower": lvl.lower,
                    "level_upper": lvl.upper,
                    "width_pct": lvl.width_pct,
                    "touches": int(touch_count_new),
                    "anchors": int(lvl.anchor_count),
                    "false_breaks": int(false_breaks_new),
                    "false_break_this": bool(false_break),
                    "dwell_bars": dwell,
                    "vol_ratio": vol_r,
                    "div_align": float(div_align),
                    "strength": float(strength),
                    "break_up": int(lvl.break_up),
                    "break_down": int(lvl.break_down),
                    "body_ok": bool(body_ok),
                    "strict_approach": bool(strict_approach),
                    "penetration_widths": float(penetration),
                    "level_age_bars": int(i - lvl.created_idx),
                }

            # 2) Обновляем пробои/переходы через зону.
            if cl > lvl.upper:
                new_side = 1
            elif cl < lvl.lower:
                new_side = -1
            else:
                new_side = 0
            if new_side != 0:
                if lvl.last_outside_side == 0:
                    lvl.last_outside_side = new_side
                elif new_side != lvl.last_outside_side:
                    if new_side > 0:
                        lvl.break_up += 1
                    else:
                        lvl.break_down += 1
                    lvl.break_events.append(i)
                    lvl.last_outside_side = new_side

            # 3) Инвалидация.
            invalid = False
            reason = ""
            if cfg.invalidation in ("both2", "both2_whipsaw"):
                if lvl.break_up >= 2 and lvl.break_down >= 2:
                    invalid = True
                    reason = "both2"
                elif cfg.invalidation == "both2_whipsaw":
                    recent = sum(1 for x in lvl.break_events if i - x <= cfg.whipsaw_window_bars)
                    if recent >= cfg.max_breaks_window:
                        invalid = True
                        reason = "whipsaw"
            if not invalid and (i - lvl.last_touch_idx) > cfg.max_idle_bars:
                invalid = True
                reason = "idle"

            if invalid:
                lvl.invalidated = True
                lvl.invalid_reason = reason
                lvl.end_idx = i
                continue
            still_active.append(lvl)

            # 4) Коммитим событие только для валидного уровня.
            if staged is not None:
                lvl.touch_count += 1
                lvl.last_bounce_idx = i
                if staged["false_break_this"]:
                    lvl.false_breaks += 1
                events.append(staged)

        active = still_active

        # 5) Подтверждаем пивот на баре p = i - k (доступен только сейчас).
        p = i - k
        if p >= k:
            if pivot_high[p]:
                center = float(high[p])
                half = center * cfg.width_pct / 2.0
                merge = None
                for lvl in active:
                    if abs(lvl.center - center) <= cfg.merge_half_widths * max(lvl.width_px, center * cfg.width_pct):
                        merge = lvl
                        break
                if merge is not None:
                    merge.anchor_count += 1
                else:
                    side_now = 1 if close[i] > center + half else (-1 if close[i] < center - half else 0)
                    lvl = _Level(next_level_id, center, cfg.width_pct, i, int(ts[i]), "high", side_now)
                    next_level_id += 1
                    active.append(lvl)
                    all_levels.append(lvl)
            if pivot_low[p]:
                center = float(low[p])
                half = center * cfg.width_pct / 2.0
                merge = None
                for lvl in active:
                    if abs(lvl.center - center) <= cfg.merge_half_widths * max(lvl.width_px, center * cfg.width_pct):
                        merge = lvl
                        break
                if merge is not None:
                    merge.anchor_count += 1
                else:
                    side_now = 1 if close[i] > center + half else (-1 if close[i] < center - half else 0)
                    lvl = _Level(next_level_id, center, cfg.width_pct, i, int(ts[i]), "low", side_now)
                    next_level_id += 1
                    active.append(lvl)
                    all_levels.append(lvl)

    events_df = pd.DataFrame(events)
    if not events_df.empty:
        events_df = events_df.sort_values(["signal_ts", "level_id", "side"]).reset_index(drop=True)
        events_df["datetime"] = pd.to_datetime(events_df["signal_ts"], unit="ms", utc=True)
    levels_df = pd.DataFrame([lv.diagnostics() for lv in all_levels])
    if not levels_df.empty:
        levels_df["created_datetime"] = pd.to_datetime(levels_df["created_ts"], unit="ms", utc=True)

    summary = {
        "config": asdict(cfg),
        "bars": int(n),
        "ts_start": int(ts[0]),
        "ts_end": int(ts[-1]),
        "n_levels": int(len(all_levels)),
        "n_levels_invalidated": int(sum(1 for lv in all_levels if lv.invalidated)),
        "n_events": int(len(events_df)),
        "n_long": int((events_df["side"] == 1).sum()) if not events_df.empty else 0,
        "n_short": int((events_df["side"] == -1).sum()) if not events_df.empty else 0,
        "n_unique_event_levels": int(events_df["level_id"].nunique()) if not events_df.empty else 0,
    }
    return events_df, levels_df, summary


def load_bars(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Smoke-запуск детектора уровней")
    ap.add_argument("--bars", default="levels/cache/BTCUSDT_15m.csv")
    ap.add_argument("--width-pct", type=float, default=0.004)
    ap.add_argument("--pivot-len", type=int, default=4)
    args = ap.parse_args()
    bars = load_bars(args.bars)
    events, levels, summary = detect_levels(
        bars, LevelConfig(width_pct=args.width_pct, pivot_len=args.pivot_len)
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(events.head(10).to_string())
    print(levels.head(10).to_string())
