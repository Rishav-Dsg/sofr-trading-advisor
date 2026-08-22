"""
Curve analytics: forward rates, spreads, z-scores, historical comparison.

These are the outputs the MarketStructureAgent and RiskAgent will consume.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from .curve_builder import SOFRCurve, SOFRCurveBuilder

logger = logging.getLogger(__name__)


class CurveAnalytics:
    """
    Higher-level analytics on top of SOFRCurve objects.

    Typical usage:
        analytics = CurveAnalytics()
        spreads = analytics.key_spreads(curve)
        zscore = analytics.spread_zscore(curve_history, "2s5s", window=60)
    """

    # Key benchmark spreads: (short_tenor, long_tenor, label)
    BENCHMARK_SPREADS = [
        (0.25, 2.0,  "3m2y"),
        (0.25, 5.0,  "3m5y"),
        (2.0,  5.0,  "2s5s"),
        (2.0,  10.0, "2s10s"),
        (5.0,  10.0, "5s10s"),
    ]

    def key_spreads(self, curve: SOFRCurve) -> dict[str, float]:
        """
        Calculate benchmark spread levels (in bps) for a single curve.
        Returns {label: bps}.
        """
        spreads = {}
        for t1, t2, label in self.BENCHMARK_SPREADS:
            try:
                r1 = curve.rate_at(t1)
                r2 = curve.rate_at(t2)
                spreads[label] = round((r2 - r1) * 10_000, 2)
            except Exception:
                spreads[label] = float("nan")
        return spreads

    def forward_rates_grid(
        self,
        curve: SOFRCurve,
        horizons: list[float] = [0.25, 0.5, 1.0, 2.0],
        tenors: list[float] = [0.25, 0.5, 1.0, 2.0, 5.0],
    ) -> pd.DataFrame:
        """
        Build a forward-rate matrix.
        Rows = start horizon, Cols = forward tenor length.
        Values are annualised forward rates in %.
        """
        data = {}
        for h in horizons:
            row = {}
            for t in tenors:
                try:
                    row[f"{t}y fwd"] = round(curve.forward_rate(h, h + t) * 100, 4)
                except Exception:
                    row[f"{t}y fwd"] = float("nan")
            data[f"{h}y start"] = row
        return pd.DataFrame(data).T

    def historical_spreads(
        self,
        curve_history: dict[str, SOFRCurve],
    ) -> pd.DataFrame:
        """
        Compute key spreads across a history of curves.
        Returns DataFrame indexed by date with one column per spread.
        """
        records = []
        for date, curve in sorted(curve_history.items()):
            row = {"date": date}
            row.update(self.key_spreads(curve))
            records.append(row)
        df = pd.DataFrame(records).set_index("date")
        df.index = pd.to_datetime(df.index)
        return df

    def spread_zscores(
        self,
        spread_history: pd.DataFrame,
        window: int = 60,
    ) -> pd.DataFrame:
        """
        Rolling z-scores for each spread.
        Z-score > 2 or < -2 flags historically extreme levels.
        """
        means = spread_history.rolling(window).mean()
        stds = spread_history.rolling(window).std()
        zscores = (spread_history - means) / stds
        return zscores.round(3)

    def curve_slope(self, curve: SOFRCurve) -> dict[str, float]:
        """
        Slope metrics: steepness, curvature, and level.
        Useful for classifying the curve regime.
        """
        r_short  = curve.rate_at(0.25) * 100
        r_2y     = curve.rate_at(2.0)  * 100
        r_5y     = curve.rate_at(5.0)  * 100
        r_10y    = curve.rate_at(10.0) * 100 if curve.tenors[-1] >= 10 else None

        slope_2s5s  = r_5y - r_2y
        curvature   = (r_short + r_5y) / 2 - r_2y  # butterfly

        regime = "normal"
        if slope_2s5s < -10:
            regime = "inverted"
        elif slope_2s5s < 0:
            regime = "flat/slightly inverted"
        elif slope_2s5s > 50:
            regime = "steep"

        result = {
            "level_3m":    round(r_short, 4),
            "level_2y":    round(r_2y, 4),
            "level_5y":    round(r_5y, 4),
            "slope_2s5s":  round(slope_2s5s, 4),
            "curvature":   round(curvature, 4),
            "regime":      regime,
        }
        if r_10y:
            result["level_10y"] = round(r_10y, 4)
            result["slope_2s10s"] = round(r_10y - r_2y, 4)
        return result

    def dv01_ladder(
        self,
        curve: SOFRCurve,
        positions: dict[str, tuple[float, float]],  # {label: (tenor, notional)}
    ) -> pd.DataFrame:
        """
        Calculate DV01 for a portfolio of positions.

        Args:
            positions: {label: (tenor_years, notional_usd)}
                e.g. {"SR3H5_long": (0.21, 5_000_000)}

        Returns DataFrame with tenor, notional, DV01 per position.
        """
        rows = []
        for label, (tenor, notional) in positions.items():
            dv01 = curve.dv01(tenor, notional)
            rows.append({
                "position": label,
                "tenor_years": tenor,
                "notional_usd": notional,
                "dv01_usd": round(dv01, 2),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df.loc["NET"] = df[["dv01_usd"]].sum()
            df.loc["NET", "position"] = "NET"
        return df

    def scenario_pnl(
        self,
        curve: SOFRCurve,
        positions: dict[str, tuple[float, float]],
        scenarios: Optional[list[tuple[str, int]]] = None,
    ) -> pd.DataFrame:
        """
        P&L table across rate scenarios.

        Args:
            positions: {label: (tenor, notional)}
            scenarios: list of (name, shock_bps) tuples

        Returns DataFrame: rows=scenarios, cols=positions + total.
        """
        if scenarios is None:
            scenarios = [
                ("−50bp",  -50), ("−25bp", -25), ("−10bp", -10),
                ("Base",     0),
                ("+10bp",   10), ("+25bp",  25), ("+50bp",  50),
            ]

        # Base DV01s
        dv01s = {
            label: curve.dv01(tenor, notional)
            for label, (tenor, notional) in positions.items()
        }

        rows = []
        for name, shock_bps in scenarios:
            row = {"scenario": name, "shock_bps": shock_bps}
            total = 0.0
            for label, dv01 in dv01s.items():
                # P&L ≈ −DV01 × shock_bps (long position gains when rates fall)
                pnl = -dv01 * shock_bps
                row[label] = round(pnl, 0)
                total += pnl
            row["TOTAL"] = round(total, 0)
            rows.append(row)

        return pd.DataFrame(rows).set_index("scenario")

    # ── Fast, dict-returning variants (no pandas construction) ──────
    #
    # dv01_ladder() and scenario_pnl() above build a pandas DataFrame
    # every call. Profiling risk_agent.py — the only production hot-path
    # caller of either — showed that's pure overhead: both call sites
    # immediately flatten the DataFrame back into a dict for the LLM
    # tool result and discard it. These do the same computation
    # vectorized with numpy and skip the DataFrame entirely.
    # Benchmarked ~150x faster; values match the DataFrame versions to
    # within float rounding (the DataFrame versions round each position
    # before summing NET/TOTAL, these round once at the end, so sums can
    # differ by a fraction of a cent — see test_dv01_ladder_fast_matches_original).

    def dv01_ladder_fast(
        self,
        curve: SOFRCurve,
        positions: dict[str, tuple[float, float]],
    ) -> dict:
        """Vectorized equivalent of dv01_ladder(); returns a plain dict."""
        if not positions:
            return {"dv01_by_position": {}, "net_dv01": 0.0}

        labels    = list(positions.keys())
        tenors    = np.array([positions[l][0] for l in labels])
        notionals = np.array([positions[l][1] for l in labels])

        rates = np.interp(tenors, curve.tenors, curve.rates)
        dfac  = np.exp(-rates * tenors)
        dv01  = notionals * tenors * dfac * 0.0001

        return {
            "dv01_by_position": {l: round(float(v), 2) for l, v in zip(labels, dv01)},
            "net_dv01": round(float(dv01.sum()), 2),
        }

    def scenario_pnl_fast(
        self,
        curve: SOFRCurve,
        positions: dict[str, tuple[float, float]],
        scenarios: Optional[list[tuple[str, int]]] = None,
    ) -> dict:
        """Vectorized equivalent of scenario_pnl(); returns a plain dict."""
        if scenarios is None:
            scenarios = [
                ("−50bp",  -50), ("−25bp", -25), ("−10bp", -10),
                ("Base",     0),
                ("+10bp",   10), ("+25bp",  25), ("+50bp",  50),
            ]

        if not positions:
            return {name: {"by_position": {}, "total": 0.0} for name, _ in scenarios}

        labels    = list(positions.keys())
        tenors    = np.array([positions[l][0] for l in labels])
        notionals = np.array([positions[l][1] for l in labels])

        rates = np.interp(tenors, curve.tenors, curve.rates)
        dfac  = np.exp(-rates * tenors)
        dv01  = notionals * tenors * dfac * 0.0001

        out = {}
        for name, shock_bps in scenarios:
            pnl = -dv01 * shock_bps
            out[name] = {
                "by_position": {l: round(float(v), 0) for l, v in zip(labels, pnl)},
                "total": round(float(pnl.sum()), 0),
            }
        return out