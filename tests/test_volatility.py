"""
Tests for analytics/volatility.py — realized vol from cached FRED history.

Run: pytest tests/test_volatility.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analytics.volatility import compute_realized_vol, classify_vol_regime, compute_vol_metrics


def make_rate_series(n=200, daily_bp_std=5.0, seed=42, with_gaps=False):
    """Synthetic daily rate series (percent) with controllable realized vol."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    changes_pct = rng.normal(0, daily_bp_std / 100.0, n)  # bps -> pct points
    levels = 4.5 + np.cumsum(changes_pct)
    series = pd.Series(levels, index=dates)
    if with_gaps:
        # simulate FRED's blank-row holidays: a handful of NaN in the middle
        gap_idx = dates[[20, 21, 60, 100, 101, 102]]
        series.loc[gap_idx] = np.nan
    return series


class TestComputeRealizedVol:
    def test_shape_and_warmup(self):
        s = make_rate_series(n=100)
        vol = compute_realized_vol(s, window=20)
        assert len(vol) == len(s)
        # diff() consumes one point before the rolling window even starts,
        # so the warmup is window+1, not window.
        assert vol.iloc[:20].isna().all()
        assert vol.iloc[20:].notna().all()

    def test_scales_with_input_volatility(self):
        calm  = compute_realized_vol(make_rate_series(n=150, daily_bp_std=2.0, seed=1), window=20)
        wild  = compute_realized_vol(make_rate_series(n=150, daily_bp_std=20.0, seed=1), window=20)
        assert wild.dropna().mean() > calm.dropna().mean()

    def test_robust_to_scattered_nan_holidays(self):
        """A NaN row (FRED's holiday convention) shouldn't poison windows
        long after it, once past the immediate warmup around each gap."""
        clean = make_rate_series(n=150, with_gaps=False)
        gappy = make_rate_series(n=150, with_gaps=True)
        vol_clean = compute_realized_vol(clean, window=20)
        vol_gappy = compute_realized_vol(gappy, window=20)
        # last 30 readings are far from every gap — should both be valid numbers
        assert vol_clean.dropna().tail(30).notna().all()
        assert vol_gappy.dropna().tail(30).notna().all()

    def test_annualization_matches_manual_calc(self):
        s = make_rate_series(n=100, daily_bp_std=10.0, seed=7)
        vol = compute_realized_vol(s, window=30)
        bps_changes = s.diff().dropna() * 100
        manual = bps_changes.iloc[-30:].std() * np.sqrt(252)
        assert vol.dropna().iloc[-1] == pytest.approx(manual, rel=1e-6)


class TestClassifyVolRegime:
    def test_high_percentile_is_high_regime(self):
        hist = pd.Series(np.linspace(10, 50, 100))
        regime, pct = classify_vol_regime(49.5, hist)
        assert regime == "high"
        assert pct >= 90

    def test_low_percentile_is_low_regime(self):
        hist = pd.Series(np.linspace(10, 50, 100))
        regime, pct = classify_vol_regime(10.5, hist)
        assert regime == "low"
        assert pct < 30

    def test_empty_history_defaults_to_normal(self):
        regime, pct = classify_vol_regime(30.0, pd.Series([], dtype=float))
        assert regime == "normal"
        assert pct == 50.0


class TestComputeVolMetrics:
    def test_returns_none_on_insufficient_history(self):
        s = make_rate_series(n=15)  # shorter than window + buffer
        assert compute_vol_metrics(s, window=20) is None

    def test_real_output_shape(self):
        s = make_rate_series(n=200, daily_bp_std=8.0)
        result = compute_vol_metrics(s, window=20)
        assert result is not None
        assert set(result) == {"realized_vol_bps", "vol_percentile", "vol_regime", "window_days"}
        assert result["vol_regime"] in {"low", "normal", "elevated", "high"}
        assert result["realized_vol_bps"] > 0

    def test_against_real_cached_fred_data(self):
        """Sanity check against the actual cached SOFR history in this repo."""
        from data.ingestion.fred_ingestion import FREDIngestion

        fred = FREDIngestion(api_key="")
        sofr = fred.fetch("SOFR", start="2023-01-01")
        result = compute_vol_metrics(sofr, window=20)
        assert result is not None
        assert 0 < result["realized_vol_bps"] < 500  # sane bp-vol range
        assert result["vol_regime"] in {"low", "normal", "elevated", "high"}
