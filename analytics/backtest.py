"""
analytics/backtest.py
=======================
Backtests the core statistical premise behind curve-signal confidence:
that a spread trading at an extreme rolling z-score tends to mean-revert.

This tests ONLY the deterministic signal-generation layer - exactly what
MarketStructureAgent + signal_generator.py compute in production, replayed
across cached history with the same weekly build frequency, the same
60-period rolling window, and the same 1.5 |z| threshold and
long/short-below/above-mean convention as signal_generator.py. It does
NOT and cannot backtest the LLM's strategy synthesis on top of it - that
would require replaying historical LLM calls, which isn't reproducible
across model versions and isn't attempted here.

No LLM code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from data.curve.curve_builder import SOFRCurveBuilder
from data.curve.curve_analytics import CurveAnalytics


@dataclass
class SignalEvent:
    date: str
    spread_label: str
    zscore: float
    direction: str  # "long" | "short" — same convention as signal_generator.py
    entry_bps: float
    horizon_weeks: int
    future_bps: Optional[float] = None
    move_bps: Optional[float] = None
    reverted: Optional[bool] = None  # True if the spread moved as the signal predicted


@dataclass
class BacktestResult:
    events: list[SignalEvent]
    threshold: float
    window: int

    def hit_rate(
        self,
        min_abs_z: float = 0.0,
        max_abs_z: Optional[float] = None,
        spread_label: Optional[str] = None,
        horizon_weeks: Optional[int] = None,
    ) -> dict:
        """Hit rate + standard error over the events matching the given filters."""
        rows = [
            e for e in self.events
            if e.reverted is not None
            and abs(e.zscore) >= min_abs_z
            and (max_abs_z is None or abs(e.zscore) < max_abs_z)
            and (spread_label is None or e.spread_label == spread_label)
            and (horizon_weeks is None or e.horizon_weeks == horizon_weeks)
        ]
        n = len(rows)
        if n == 0:
            return {"n": 0, "hits": 0, "hit_rate": None, "se": None}
        hits = sum(1 for e in rows if e.reverted)
        p = hits / n
        se = round((p * (1 - p) / n) ** 0.5, 3) if n > 1 else None
        return {"n": n, "hits": hits, "hit_rate": round(p, 3), "se": se}


def backtest_mean_reversion_signals(
    fred_df: pd.DataFrame,
    threshold: float = 1.5,
    window: int = 60,
    horizons_weeks: tuple[int, ...] = (4, 12),
) -> BacktestResult:
    """
    Replay production's signal-generation logic across history and check
    whether each fired signal's spread actually moved back toward its
    rolling mean over the following `horizons_weeks`.
    """
    builder = SOFRCurveBuilder()
    analytics = CurveAnalytics()

    history = builder.build_history(fred_df, method="cubic_spline", freq="W")
    spread_history = analytics.historical_spreads(history)
    zscores = analytics.spread_zscores(spread_history, window=window)

    events: list[SignalEvent] = []
    dates = spread_history.index

    for i, date in enumerate(dates):
        for spread_label in spread_history.columns:
            z = zscores.loc[date, spread_label]
            if pd.isna(z) or abs(z) < threshold:
                continue

            entry_bps = spread_history.loc[date, spread_label]
            if pd.isna(entry_bps):
                continue

            direction = "long" if z < 0 else "short"

            for h in horizons_weeks:
                future_idx = i + h
                if future_idx >= len(dates):
                    events.append(SignalEvent(
                        date=str(date.date()), spread_label=spread_label,
                        zscore=round(float(z), 3), direction=direction,
                        entry_bps=round(float(entry_bps), 2), horizon_weeks=h,
                    ))
                    continue

                future_bps = spread_history.loc[dates[future_idx], spread_label]
                if pd.isna(future_bps):
                    events.append(SignalEvent(
                        date=str(date.date()), spread_label=spread_label,
                        zscore=round(float(z), 3), direction=direction,
                        entry_bps=round(float(entry_bps), 2), horizon_weeks=h,
                    ))
                    continue

                move = float(future_bps - entry_bps)
                reverted = (direction == "long" and move > 0) or (direction == "short" and move < 0)

                events.append(SignalEvent(
                    date=str(date.date()), spread_label=spread_label,
                    zscore=round(float(z), 3), direction=direction,
                    entry_bps=round(float(entry_bps), 2), horizon_weeks=h,
                    future_bps=round(float(future_bps), 2), move_bps=round(move, 2),
                    reverted=reverted,
                ))

    return BacktestResult(events=events, threshold=threshold, window=window)


def baseline_hit_rate(
    fred_df: pd.DataFrame,
    horizons_weeks: tuple[int, ...] = (4, 12),
) -> dict:
    """
    Unconditional baseline: across ALL weeks (no signal required), what
    fraction of the time does a spread happen to move up vs down over the
    same horizons? A signal is only informative if it beats this.
    """
    builder = SOFRCurveBuilder()
    analytics = CurveAnalytics()
    history = builder.build_history(fred_df, method="cubic_spline", freq="W")
    spread_history = analytics.historical_spreads(history)
    dates = spread_history.index

    results = {}
    for h in horizons_weeks:
        ups = downs = total = 0
        for i, date in enumerate(dates):
            future_idx = i + h
            if future_idx >= len(dates):
                continue
            for spread_label in spread_history.columns:
                entry  = spread_history.loc[date, spread_label]
                future = spread_history.loc[dates[future_idx], spread_label]
                if pd.isna(entry) or pd.isna(future):
                    continue
                total += 1
                if future > entry:
                    ups += 1
                elif future < entry:
                    downs += 1
        results[h] = {
            "n": total,
            "p_up":   round(ups / total, 3) if total else None,
            "p_down": round(downs / total, 3) if total else None,
        }
    return results
