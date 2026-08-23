"""
analytics/volatility.py
=========================
Deterministic realized-volatility measurement from cached rate history.

This replaces the previous hardcoded vol stub in RiskAgent (`move_index`
was a frozen 128.4 on every single run, regardless of what the market was
actually doing). The ICE BofA MOVE index (implied vol on Treasury options)
isn't available through FRED, so this computes REALIZED volatility instead
- the honest, computable alternative when implied-vol data isn't
accessible. It is explicitly NOT the MOVE index; callers should not treat
it as one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_realized_vol(rate_series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling annualized basis-point volatility of daily rate changes.

    rate_series values are in percent (FRED convention, e.g. 4.30 = 4.30%).
    Daily changes are converted to basis points, then annualized by
    sqrt(252) trading days - the standard realized-vol convention.

    Returns a Series aligned to the (NaN-dropped) input index (shorter
    than `window`-day warmup). NaN rows (e.g. holidays FRED reports as
    blank rather than omitting) are dropped first so a single missing
    reading can't poison every rolling window that contains it.
    """
    rate_series = rate_series.dropna()
    daily_bps_change = rate_series.diff() * 100  # percentage points -> bps
    rolling_std = daily_bps_change.rolling(window).std()
    return rolling_std * np.sqrt(252)


def classify_vol_regime(
    current_vol: float,
    historical_vol: pd.Series,
) -> tuple[str, float]:
    """
    Classify current realized vol against its own historical percentile.

    Absolute thresholds (like the MOVE index's traditional 90/120/140
    bands) don't transfer to a realized bp-vol series with a totally
    different numeric range, so this classifies relative to the series'
    own trailing distribution instead.

    Returns (regime, percentile), regime in {"low","normal","elevated","high"}.
    """
    hist = historical_vol.dropna()
    if hist.empty or pd.isna(current_vol):
        return "normal", 50.0

    percentile = float((hist < current_vol).mean() * 100)

    if percentile >= 90:
        regime = "high"
    elif percentile >= 70:
        regime = "elevated"
    elif percentile >= 30:
        regime = "normal"
    else:
        regime = "low"

    return regime, round(percentile, 1)


def compute_vol_metrics(rate_series: pd.Series, window: int = 20) -> dict | None:
    """
    Full vol-metrics computation for RiskAgent._get_vol_metrics().

    Returns None if there isn't enough history to compute a meaningful
    reading (needs at least `window` + a bit of trailing history for the
    percentile comparison to mean anything), so callers can fall back to
    the synthetic stub cleanly.
    """
    rate_series = rate_series.dropna()
    if len(rate_series) < window + 10:
        return None

    vol_series = compute_realized_vol(rate_series, window=window)
    current_vol = vol_series.dropna().iloc[-1] if not vol_series.dropna().empty else None
    if current_vol is None:
        return None

    regime, percentile = classify_vol_regime(current_vol, vol_series)

    return {
        "realized_vol_bps": round(float(current_vol), 2),
        "vol_percentile": percentile,
        "vol_regime": regime,
        "window_days": window,
    }
