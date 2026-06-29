"""
SOFR OIS Yield Curve Construction.

Builds a smooth OIS discount curve from:
  1. Overnight SOFR (anchor)
  2. SOFR term averages (30d, 90d, 180d)
  3. Treasury yields as SOFR-spread proxies for longer tenors
  4. Futures-implied rates (if available)

Methods:
  - Nelson-Siegel parametric fit
  - Cubic spline bootstrap
  - Parallel shift / butterfly scenario generation
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


# ── Data structures ──────────────────────────────────────────────

@dataclass
class CurvePoint:
    tenor_years: float
    rate: float          # annualised, decimal (e.g. 0.0531)
    source: str          # "sofr_spot" | "term_rate" | "futures" | "treasury"
    date: Optional[str] = None


@dataclass
class SOFRCurve:
    """
    A fitted SOFR OIS curve on a single date.

    Attributes:
        date:        curve date (YYYY-MM-DD)
        pillars:     raw input CurvePoints
        tenors:      fine grid (years) for interpolated curve
        rates:       interpolated rates on the fine grid
        method:      fitting method used
        ns_params:   Nelson-Siegel β0,β1,β2,λ (if method='nelson_siegel')
    """
    date: str
    pillars: list[CurvePoint]
    tenors: np.ndarray = field(default_factory=lambda: np.array([]))
    rates: np.ndarray = field(default_factory=lambda: np.array([]))
    method: str = "cubic_spline"
    ns_params: Optional[dict] = None

    # ── Derived quantities ──────────────────────────────────────

    def rate_at(self, tenor_years: float) -> float:
        """Interpolate rate at an arbitrary tenor."""
        if len(self.tenors) == 0:
            raise RuntimeError("Curve has not been fitted yet.")
        return float(np.interp(tenor_years, self.tenors, self.rates))

    def discount_factor(self, tenor_years: float) -> float:
        """Zero-coupon discount factor: exp(−r·T)."""
        r = self.rate_at(tenor_years)
        return float(np.exp(-r * tenor_years))

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously-compounded forward rate between t1 and t2."""
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return float(np.log(df1 / df2) / (t2 - t1))

    def dv01(self, tenor_years: float, notional: float = 1_000_000) -> float:
        """
        Analytical DV01 for a zero-coupon position.
        DV01 ≈ notional × tenor × discount_factor × 0.0001
        """
        df = self.discount_factor(tenor_years)
        return notional * tenor_years * df * 0.0001

    def to_dataframe(self) -> pd.DataFrame:
        """Return the interpolated curve as a DataFrame."""
        return pd.DataFrame({"tenor_years": self.tenors, "rate": self.rates * 100})

    def pillar_dataframe(self) -> pd.DataFrame:
        """Return raw input pillars as a DataFrame."""
        return pd.DataFrame([
            {"tenor_years": p.tenor_years, "rate_pct": p.rate * 100, "source": p.source}
            for p in self.pillars
        ])

    def apply_shock(self, shock_bps: float, kind: str = "parallel") -> "SOFRCurve":
        """
        Return a shocked copy of the curve.

        kind:
            'parallel'   — shift all tenors by shock_bps
            'flattener'  — short end +shock_bps, long end −shock_bps
            'steepener'  — short end −shock_bps, long end +shock_bps
            'butterfly'  — belly up/down by shock_bps, wings unchanged
        """
        s = shock_bps / 10_000
        t = self.tenors
        max_t = t[-1] if len(t) > 0 else 10.0

        if kind == "parallel":
            shocked = self.rates + s
        elif kind == "flattener":
            ramp = t / max_t  # 0 at short end, 1 at long end
            shocked = self.rates + s * (1 - ramp) - s * ramp
        elif kind == "steepener":
            ramp = t / max_t
            shocked = self.rates - s * (1 - ramp) + s * ramp
        elif kind == "butterfly":
            # Gaussian bump on the belly (≈2y tenor)
            belly = 2.0
            bump = np.exp(-0.5 * ((t - belly) / 1.5) ** 2)
            shocked = self.rates + s * bump
        else:
            raise ValueError(f"Unknown shock kind: {kind!r}")

        new = SOFRCurve(
            date=self.date,
            pillars=self.pillars,
            tenors=t.copy(),
            rates=shocked,
            method=self.method + f"_shocked_{kind}_{shock_bps}bps",
        )
        return new


# ── Curve builder ────────────────────────────────────────────────

class SOFRCurveBuilder:
    """
    Constructs daily SOFR OIS curves from FRED + optional futures data.

    Typical usage:
        builder = SOFRCurveBuilder()
        curve = builder.build(fred_data, date="2025-01-15")
        print(curve.rate_at(2.0))   # 2-year SOFR OIS rate
    """

    # Default SOFR–Treasury basis spread (bps) by tenor.
    # SOFR OIS typically trades slightly below Treasury yields (credit-free).
    # These are rough historical averages; a real system would estimate them.
    SOFR_TREASURY_BASIS = {
        0.25: -2,   # bps below Treasury
        0.5:  -3,
        1.0:  -5,
        2.0:  -8,
        3.0: -10,
        5.0: -12,
    }

    def build(
        self,
        fred_df: pd.DataFrame,
        date: Optional[str] = None,
        futures_df: Optional[dict[str, pd.DataFrame]] = None,
        method: str = "cubic_spline",
    ) -> SOFRCurve:
        """
        Build a SOFR curve for a single date.

        Args:
            fred_df:    DataFrame from FREDIngestion.fetch_multiple()
            date:       curve date; defaults to last available date
            futures_df: optional dict {label: DataFrame} from FuturesIngestion
            method:     'cubic_spline' or 'nelson_siegel'
        """
        if date is None:
            date = str(fred_df.index[-1].date())

        pillars = self._extract_pillars(fred_df, date, futures_df)
        pillars = sorted(pillars, key=lambda p: p.tenor_years)

        if len(pillars) < 2:
            raise ValueError(f"Not enough curve pillars on {date} (got {len(pillars)}).")

        tenors = np.linspace(
            pillars[0].tenor_years,
            pillars[-1].tenor_years,
            num=500,
        )

        if method == "nelson_siegel":
            rates, ns_params = self._nelson_siegel_fit(pillars, tenors)
            curve = SOFRCurve(date, pillars, tenors, rates, method, ns_params)
        else:
            rates = self._cubic_spline_fit(pillars, tenors)
            curve = SOFRCurve(date, pillars, tenors, rates, method)

        logger.info(
            "Curve built [%s | %s] — %d pillars, short=%.3f%% long=%.3f%%",
            date, method, len(pillars),
            curve.rate_at(pillars[0].tenor_years) * 100,
            curve.rate_at(pillars[-1].tenor_years) * 100,
        )
        return curve

    def build_history(
        self,
        fred_df: pd.DataFrame,
        method: str = "cubic_spline",
        freq: str = "W",  # 'D' for daily, 'W' for weekly (faster)
    ) -> dict[str, SOFRCurve]:
        """
        Build a curve for each date in fred_df at the given frequency.
        Returns {date_str: SOFRCurve}.
        """
        dates = pd.DatetimeIndex(fred_df.index)
        if freq == "W":
            dates = dates[dates.weekday == 4]  # Fridays only
        elif freq == "M":
            dates = dates[dates.is_month_end]

        curves = {}
        for dt in dates:
            date_str = str(dt.date())
            try:
                curves[date_str] = self.build(fred_df, date=date_str, method=method)
            except Exception as exc:
                logger.debug("Skipping %s: %s", date_str, exc)
        logger.info("Built %d historical curves.", len(curves))
        return curves

    # ── Pillar extraction ────────────────────────────────────────

    def _extract_pillars(
        self,
        df: pd.DataFrame,
        date: str,
        futures_df: Optional[dict[str, pd.DataFrame]],
    ) -> list[CurvePoint]:
        pillars: list[CurvePoint] = []

        def _get(col: str) -> Optional[float]:
            if col not in df.columns:
                return None
            row = df.loc[:date, col].dropna()
            if row.empty:
                return None
            return float(row.iloc[-1]) / 100.0  # FRED reports in percent

        # Overnight SOFR
        r = _get("sofr")
        if r is not None:
            pillars.append(CurvePoint(1/365, r, "sofr_spot", date))
            pillars.append(CurvePoint(1/12, r, "sofr_spot", date))  # 1m anchor

        # Term SOFR averages
        for col, tenor in [("sofr_30d_avg", 30/365), ("sofr_90d_avg", 90/365),
                           ("sofr_180d_avg", 180/365)]:
            r = _get(col)
            if r is not None:
                pillars.append(CurvePoint(tenor, r, "term_rate", date))

        # Treasury yields adjusted for SOFR–Treasury basis
        tenor_map = {
            "t_1m": 1/12, "t_3m": 3/12, "t_6m": 6/12,
            "t_1y": 1.0,  "t_2y": 2.0,  "t_3y": 3.0,
            "t_5y": 5.0,  "t_10y": 10.0,
        }
        for col, tenor in tenor_map.items():
            r = _get(col)
            if r is not None:
                basis = self.SOFR_TREASURY_BASIS.get(tenor, -10) / 10_000
                pillars.append(CurvePoint(tenor, r + basis, "treasury", date))

        # Futures-implied rates
        if futures_df:
            # SR3 expiry → approximate mid-tenor in years
            expiry_tenors = {
                "SR3H5": 0.21, "SR3M5": 0.46, "SR3U5": 0.71,
                "SR3Z5": 0.96, "SR3H6": 1.21, "SR3M6": 1.46,
            }
            for label, fdf in futures_df.items():
                tenor = expiry_tenors.get(label)
                if tenor is None:
                    continue
                row = fdf.loc[:date, "implied_rate"].dropna()
                if row.empty:
                    continue
                pillars.append(CurvePoint(tenor, float(row.iloc[-1]) / 100.0,
                                          "futures", date))

        return pillars

    # ── Fitting methods ──────────────────────────────────────────

    @staticmethod
    def _cubic_spline_fit(
        pillars: list[CurvePoint],
        tenors: np.ndarray,
    ) -> np.ndarray:
        x = np.array([p.tenor_years for p in pillars])
        y = np.array([p.rate for p in pillars])
        cs = CubicSpline(x, y, bc_type="natural")
        return cs(tenors)

    @staticmethod
    def _nelson_siegel_fit(
        pillars: list[CurvePoint],
        tenors: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """
        Fit Nelson-Siegel model:
            r(T) = β0 + β1*(1−exp(−T/λ))/(T/λ) + β2*((1−exp(−T/λ))/(T/λ) − exp(−T/λ))
        """
        x = np.array([p.tenor_years for p in pillars])
        y = np.array([p.rate for p in pillars])

        def ns(T: np.ndarray, b0: float, b1: float, b2: float, lam: float) -> np.ndarray:
            lam = max(lam, 0.01)
            m = T / lam
            return b0 + b1 * (1 - np.exp(-m)) / m + b2 * ((1 - np.exp(-m)) / m - np.exp(-m))

        def loss(params):
            b0, b1, b2, lam = params
            pred = ns(x, b0, b1, b2, lam)
            return np.sum((pred - y) ** 2)

        # sensible starting values
        x0 = [y[-1], y[0] - y[-1], 0.0, 1.5]
        bounds = [(0, 0.2), (-0.2, 0.2), (-0.2, 0.2), (0.1, 10.0)]
        res = minimize(loss, x0, bounds=bounds, method="L-BFGS-B")
        b0, b1, b2, lam = res.x
        fitted = ns(tenors, b0, b1, b2, lam)
        params = {"beta0": b0, "beta1": b1, "beta2": b2, "lambda": lam}
        return fitted, params