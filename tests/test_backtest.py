"""
Tests for analytics/backtest.py.

These validate the backtest MEASUREMENT TOOL is correct (detects known
mean-reversion when it's really there, reports ~50% on a pure random
walk where there's nothing to detect) — not whether real market data
shows an edge, which isn't a "correct/incorrect" unit-test question.

Run: pytest tests/test_backtest.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from analytics.backtest import (
    SignalEvent,
    BacktestResult,
    backtest_mean_reversion_signals,
    baseline_hit_rate,
)


# ── BacktestResult.hit_rate() — pure aggregation logic, hand-built events ──

def make_event(spread_label="3m2y", zscore=2.0, direction="short", reverted=True, horizon_weeks=4):
    return SignalEvent(
        date="2024-01-01", spread_label=spread_label, zscore=zscore,
        direction=direction, entry_bps=10.0, horizon_weeks=horizon_weeks,
        future_bps=8.0, move_bps=-2.0, reverted=reverted,
    )


class TestBacktestResultHitRate:
    def test_basic_hit_rate(self):
        events = [make_event(reverted=True)] * 6 + [make_event(reverted=False)] * 4
        result = BacktestResult(events=events, threshold=1.5, window=60)
        stats = result.hit_rate()
        assert stats == {"n": 10, "hits": 6, "hit_rate": 0.6, "se": pytest.approx(0.155, abs=0.01)}

    def test_ignores_incomplete_events(self):
        """Events with reverted=None (ran past the end of history) are excluded."""
        events = [make_event(reverted=True), make_event(reverted=None)]
        result = BacktestResult(events=events, threshold=1.5, window=60)
        assert result.hit_rate()["n"] == 1

    def test_filters_by_zscore_bucket(self):
        events = [make_event(zscore=1.6, reverted=False), make_event(zscore=2.5, reverted=True)]
        result = BacktestResult(events=events, threshold=1.5, window=60)
        assert result.hit_rate(min_abs_z=2.0)["n"] == 1
        assert result.hit_rate(min_abs_z=2.0)["hit_rate"] == 1.0
        assert result.hit_rate(min_abs_z=1.5, max_abs_z=2.0)["hit_rate"] == 0.0

    def test_filters_by_spread_and_horizon(self):
        events = [
            make_event(spread_label="3m2y", horizon_weeks=4, reverted=True),
            make_event(spread_label="2s10s", horizon_weeks=4, reverted=False),
            make_event(spread_label="3m2y", horizon_weeks=12, reverted=False),
        ]
        result = BacktestResult(events=events, threshold=1.5, window=60)
        assert result.hit_rate(spread_label="3m2y")["n"] == 2
        assert result.hit_rate(spread_label="3m2y", horizon_weeks=4)["n"] == 1
        assert result.hit_rate(spread_label="3m2y", horizon_weeks=4)["hit_rate"] == 1.0

    def test_empty_returns_none_hit_rate(self):
        result = BacktestResult(events=[], threshold=1.5, window=60)
        assert result.hit_rate() == {"n": 0, "hits": 0, "hit_rate": None, "se": None}


# ── Full pipeline — synthetic curves with KNOWN ground-truth dynamics ──

def _synthetic_fred_df(spread_process: np.ndarray, n_weeks: int, seed: int = 0) -> pd.DataFrame:
    """
    Build a daily synthetic FRED-shaped DataFrame where the 2y/short-rate
    gap follows a caller-supplied weekly process (so 3m2y-style spreads
    inherit exactly the dynamics under test), interpolated to daily.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_weeks * 5)
    weekly_spread = pd.Series(spread_process, index=pd.bdate_range("2020-01-01", periods=n_weeks, freq="W"))
    daily_spread = weekly_spread.reindex(dates, method="ffill").bfill()

    short = 4.5 + rng.normal(0, 0.01, len(dates)).cumsum() * 0.02
    df = pd.DataFrame(index=dates)
    df["sofr"]          = short
    df["sofr_30d_avg"]  = short
    df["sofr_90d_avg"]  = short
    df["sofr_180d_avg"] = short
    df["t_3m"]           = short + 0.05
    df["t_2y"]           = short + daily_spread.values  # 3m2y-ish spread lives here
    df["t_5y"]            = short + daily_spread.values + 0.2
    df["t_10y"]           = short + daily_spread.values + 0.4
    return df


def _ou_process(n, mean=0.5, theta=0.35, sigma=0.08, seed=0):
    """Ornstein-Uhlenbeck: strongly mean-reverting by construction."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    x[0] = mean
    for i in range(1, n):
        x[i] = x[i-1] + theta * (mean - x[i-1]) + rng.normal(0, sigma)
    return x


def _random_walk(n, sigma=0.08, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, sigma, n)) + 0.5


class TestBacktestDetectsKnownDynamics:
    def test_strong_mean_reversion_scores_well_above_chance(self):
        """A spread built from an OU process (genuinely mean-reverting by
        construction) should show a hit rate meaningfully above 50%."""
        n_weeks = 150
        spread = _ou_process(n_weeks, mean=0.5, theta=0.35, sigma=0.08, seed=3)
        fred_df = _synthetic_fred_df(spread, n_weeks, seed=3)

        result = backtest_mean_reversion_signals(fred_df, threshold=1.0, window=20, horizons_weeks=(4,))
        stats = result.hit_rate()
        assert stats["n"] >= 5, "test needs enough fired signals to be meaningful"
        assert stats["hit_rate"] > 0.6

    def test_random_walk_shows_no_edge(self):
        """A pure random walk has no mean to revert to — hit rate should
        land near 50%, not systematically above it."""
        n_weeks = 150
        spread = _random_walk(n_weeks, sigma=0.10, seed=11)
        fred_df = _synthetic_fred_df(spread, n_weeks, seed=11)

        result = backtest_mean_reversion_signals(fred_df, threshold=1.0, window=20, horizons_weeks=(4,))
        stats = result.hit_rate()
        if stats["n"] >= 5:
            # generous bound — random walk should not show a strong, reliable edge
            assert stats["hit_rate"] < 0.75


class TestBaselineHitRate:
    def test_shape(self):
        fred_df = _synthetic_fred_df(_random_walk(120, seed=5), 120, seed=5)
        result = baseline_hit_rate(fred_df, horizons_weeks=(4, 12))
        assert set(result.keys()) == {4, 12}
        for h, stats in result.items():
            assert "n" in stats and "p_up" in stats and "p_down" in stats


class TestBacktestAgainstRealCachedData:
    """Locks in that the backtest runs end-to-end against the real repo
    data and produces well-formed, sane output — regression protection,
    not a claim about what the numbers mean."""

    def test_runs_against_real_fred_cache(self):
        from data.ingestion.fred_ingestion import FREDIngestion
        from config import FRED_SERIES

        fred = FREDIngestion(api_key="")
        fred_df = fred.fetch_multiple(FRED_SERIES, start="2023-01-01")

        result = backtest_mean_reversion_signals(fred_df, threshold=1.5, window=60, horizons_weeks=(4, 12))
        assert len(result.events) > 0

        stats = result.hit_rate()
        assert stats["n"] > 0
        assert 0.0 <= stats["hit_rate"] <= 1.0
