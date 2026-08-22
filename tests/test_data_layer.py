"""
Data layer tests — run without any API keys using synthetic data.

    pytest tests/test_data_layer.py -v
"""
import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.curve.curve_builder import CurvePoint, SOFRCurve, SOFRCurveBuilder
from data.curve.curve_analytics import CurveAnalytics
from data.ingestion.futures_ingestion import FuturesIngestion


# ── Fixtures ─────────────────────────────────────────────────────

def make_synthetic_fred_df(
    start: str = "2024-01-01",
    end: str = "2025-01-15",
    invert: bool = False,
) -> pd.DataFrame:
    """Synthetic FRED DataFrame for testing."""
    dates = pd.bdate_range(start, end)
    n = len(dates)
    np.random.seed(42)

    if invert:
        # inverted curve: short rates > long rates
        base = {"sofr": 5.4, "t_3m": 5.3, "t_1y": 5.0, "t_2y": 4.6, "t_5y": 4.2}
    else:
        # normal curve: short rates < long rates
        base = {"sofr": 4.3, "t_3m": 4.4, "t_1y": 4.5, "t_2y": 4.7, "t_5y": 4.9}

    data = {}
    for col, level in base.items():
        noise = np.cumsum(np.random.normal(0, 0.02, n))
        data[col] = np.clip(level + noise, 1.0, 8.0)

    data["sofr_30d_avg"]  = data["sofr"] - 0.02
    data["sofr_90d_avg"]  = data["sofr"] - 0.03
    data["sofr_180d_avg"] = data["sofr"] - 0.04
    data["t_6m"]  = (data["t_3m"] + data["t_1y"]) / 2
    data["t_3y"]  = (data["t_2y"] + data["t_5y"]) / 2
    data["t_10y"] = data["t_5y"] + 0.3
    data["fed_funds"]    = data["sofr"] + 0.05
    data["core_pce"]     = np.full(n, 2.8)
    data["unemployment"] = np.full(n, 4.1)

    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture
def fred_df():
    return make_synthetic_fred_df()


@pytest.fixture
def builder():
    return SOFRCurveBuilder()


@pytest.fixture
def curve(fred_df, builder):
    return builder.build(fred_df)


@pytest.fixture
def analytics():
    return CurveAnalytics()


# ── Curve builder tests ──────────────────────────────────────────

class TestSOFRCurveBuilder:

    def test_build_returns_curve(self, fred_df, builder):
        curve = builder.build(fred_df)
        assert isinstance(curve, SOFRCurve)
        assert len(curve.tenors) > 0
        assert len(curve.rates) > 0

    def test_curve_date(self, fred_df, builder):
        curve = builder.build(fred_df, date="2024-06-14")
        assert curve.date == "2024-06-14"

    def test_rate_at_pillar_tenors(self, fred_df, builder):
        curve = builder.build(fred_df)
        # rate should be in a reasonable range
        r_3m = curve.rate_at(0.25)
        r_2y = curve.rate_at(2.0)
        assert 0.01 < r_3m < 0.10
        assert 0.01 < r_2y < 0.10

    def test_monotone_fine_grid(self, curve):
        # tenors should be strictly increasing
        assert np.all(np.diff(curve.tenors) > 0)

    def test_nelson_siegel(self, fred_df, builder):
        curve = builder.build(fred_df, method="nelson_siegel")
        assert curve.ns_params is not None
        assert "beta0" in curve.ns_params
        r = curve.rate_at(2.0)
        assert 0.01 < r < 0.10

    def test_build_history(self, fred_df, builder):
        history = builder.build_history(fred_df, freq="W")
        assert len(history) > 0
        for date, curve in history.items():
            assert isinstance(curve, SOFRCurve)


# ── SOFRCurve method tests ───────────────────────────────────────

class TestSOFRCurve:

    def test_discount_factor_at_zero(self, curve):
        # DF at 0 should be ~1 (tiny tenor)
        df = curve.discount_factor(0.001)
        assert 0.999 < df <= 1.0

    def test_discount_factor_decreasing(self, curve):
        dfs = [curve.discount_factor(t) for t in [0.25, 1.0, 2.0, 5.0]]
        assert all(dfs[i] > dfs[i+1] for i in range(len(dfs)-1))

    def test_forward_rate_positive(self, curve):
        fwd = curve.forward_rate(1.0, 2.0)
        assert fwd > 0

    def test_dv01_increases_with_tenor(self, curve):
        dv01_1y = curve.dv01(1.0, 1_000_000)
        dv01_5y = curve.dv01(5.0, 1_000_000)
        assert dv01_5y > dv01_1y

    def test_parallel_shock(self, curve):
        shocked = curve.apply_shock(25, kind="parallel")
        # All rates should be ~25bps higher
        diff_bps = (shocked.rates - curve.rates) * 10_000
        np.testing.assert_allclose(diff_bps, 25.0, atol=0.01)

    def test_shock_kinds(self, curve):
        for kind in ["parallel", "flattener", "steepener", "butterfly"]:
            shocked = curve.apply_shock(10, kind=kind)
            assert len(shocked.rates) == len(curve.rates)

    def test_to_dataframe(self, curve):
        df = curve.to_dataframe()
        assert "tenor_years" in df.columns
        assert "rate" in df.columns
        assert len(df) == len(curve.tenors)

    def test_inverted_curve(self, builder):
        inv_df = make_synthetic_fred_df(invert=True)
        curve = builder.build(inv_df)
        regime = CurveAnalytics().curve_slope(curve)["regime"]
        assert "inverted" in regime


# ── Analytics tests ──────────────────────────────────────────────

class TestCurveAnalytics:

    def test_key_spreads(self, curve, analytics):
        spreads = analytics.key_spreads(curve)
        assert "2s5s" in spreads
        assert "3m2y" in spreads
        assert isinstance(spreads["2s5s"], float)

    def test_forward_rates_grid_shape(self, curve, analytics):
        grid = analytics.forward_rates_grid(curve)
        assert not grid.empty
        assert grid.shape[0] > 0 and grid.shape[1] > 0

    def test_historical_spreads(self, fred_df, builder, analytics):
        history = builder.build_history(fred_df, freq="W")
        spread_df = analytics.historical_spreads(history)
        assert "2s5s" in spread_df.columns
        assert len(spread_df) > 0

    def test_spread_zscores(self, fred_df, builder, analytics):
        history = builder.build_history(fred_df, freq="W")
        spread_df = analytics.historical_spreads(history)
        zscores = analytics.spread_zscores(spread_df, window=10)
        assert zscores.shape == spread_df.shape

    def test_curve_slope_regime(self, curve, analytics):
        info = analytics.curve_slope(curve)
        assert "regime" in info
        assert info["regime"] in ["normal", "steep", "flat/slightly inverted", "inverted"]

    def test_dv01_ladder(self, curve, analytics):
        positions = {
            "SR3H5_long":  (0.21, 10_000_000),
            "SR3M5_short": (0.46, -5_000_000),
        }
        df = analytics.dv01_ladder(curve, positions)
        assert "dv01_usd" in df.columns
        assert "NET" in df.index

    def test_scenario_pnl(self, curve, analytics):
        positions = {"SR3H5_long": (0.21, 10_000_000)}
        pnl = analytics.scenario_pnl(curve, positions)
        assert "TOTAL" in pnl.columns
        assert "Base" in pnl.index
        # Base scenario P&L should be ~0
        assert abs(pnl.loc["Base", "TOTAL"]) < 1.0

    def test_pnl_direction(self, curve, analytics):
        """Long position gains when rates fall."""
        positions = {"long_2y": (2.0, 10_000_000)}
        pnl = analytics.scenario_pnl(curve, positions)
        assert pnl.loc["−50bp", "TOTAL"] > 0  # rates fall → long gains
        assert pnl.loc["+50bp", "TOTAL"] < 0  # rates rise → long loses

    def test_dv01_ladder_fast_matches_original(self, curve, analytics):
        positions = {
            "SR3H5_long":  (0.21, 10_000_000),
            "SR3M5_short": (0.46, -5_000_000),
            "SR3U5_long":  (0.71,  7_500_000),
        }
        df = analytics.dv01_ladder(curve, positions)
        fast = analytics.dv01_ladder_fast(curve, positions)

        for label, (tenor, notional) in positions.items():
            assert fast["dv01_by_position"][label] == pytest.approx(
                df.loc[df["position"] == label, "dv01_usd"].iloc[0], abs=0.01
            )
        # NET vs net_dv01 can differ by a fraction of a cent — dv01_ladder()
        # rounds each position before summing, dv01_ladder_fast() sums
        # unrounded values and rounds once at the end.
        assert fast["net_dv01"] == pytest.approx(df.loc["NET", "dv01_usd"], abs=0.05)

    def test_dv01_ladder_fast_empty(self, curve, analytics):
        assert analytics.dv01_ladder_fast(curve, {}) == {"dv01_by_position": {}, "net_dv01": 0.0}

    def test_scenario_pnl_fast_matches_original(self, curve, analytics):
        positions = {"long_2y": (2.0, 10_000_000), "short_5y": (5.0, -3_000_000)}
        df = analytics.scenario_pnl(curve, positions)
        fast = analytics.scenario_pnl_fast(curve, positions)

        assert set(fast.keys()) == set(df.index)
        for scenario in df.index:
            assert fast[scenario]["total"] == pytest.approx(df.loc[scenario, "TOTAL"], abs=0.5)
            for label in positions:
                assert fast[scenario]["by_position"][label] == pytest.approx(
                    df.loc[scenario, label], abs=0.5
                )

    def test_scenario_pnl_fast_direction(self, curve, analytics):
        """Long position gains when rates fall — same invariant as test_pnl_direction."""
        positions = {"long_2y": (2.0, 10_000_000)}
        pnl = analytics.scenario_pnl_fast(curve, positions)
        assert pnl["−50bp"]["total"] > 0
        assert pnl["+50bp"]["total"] < 0


# ── Futures ingestion tests ──────────────────────────────────────

class TestFuturesIngestion:

    def test_synthetic_from_sofr(self, fred_df):
        fi = FuturesIngestion()
        sofr = fred_df["sofr"]
        synth = fi.synthetic_from_sofr(sofr, "test_contract")
        assert "close" in synth.columns
        assert "implied_rate" in synth.columns
        assert "synthetic" in synth.columns
        # price = 100 - rate
        np.testing.assert_allclose(
            synth["implied_rate"].values,
            100.0 - synth["close"].values,
            atol=1e-6,
        )

    def test_dv01_formula(self):
        fi = FuturesIngestion()
        dv01 = fi.dv01(notional=1_000_000, tenor_quarters=1)
        assert dv01 == pytest.approx(25.0)
        dv01_4q = fi.dv01(notional=1_000_000, tenor_quarters=4)
        assert dv01_4q == pytest.approx(100.0)