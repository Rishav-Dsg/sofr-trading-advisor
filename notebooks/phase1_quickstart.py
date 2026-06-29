"""
Phase 1 Quickstart — SOFR Data Layer Demo
==========================================
Run this script to verify your setup and see the full data layer in action.
No API key required — uses synthetic data.
With a FRED key it fetches live rates automatically.

    python notebooks/phase1_quickstart.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

# ── 1. Data ingestion ─────────────────────────────────────────────

print("=" * 60)
print("SOFR Trading Intelligence Platform — Phase 1 Demo")
print("=" * 60)

# Try to load real FRED data if key is available
from config import FRED_API_KEY, FRED_SERIES
from data.ingestion import FREDIngestion, FuturesIngestion

fred = FREDIngestion(api_key=FRED_API_KEY)

if FRED_API_KEY and FRED_API_KEY != "your_fred_api_key_here":
    print("\n[1] Fetching real FRED data …")
    fred_df = fred.fetch_multiple(
        {k: v for k, v in FRED_SERIES.items() if k in [
            "sofr", "sofr_30d_avg", "sofr_90d_avg", "sofr_180d_avg",
            "t_3m", "t_1y", "t_2y", "t_5y", "t_10y",
        ]},
        start="2022-01-01",
    )
    print(f"   Fetched {len(fred_df)} rows, {len(fred_df.columns)} series")
else:
    print("\n[1] No FRED key found — using synthetic data.")
    print("    (set FRED_API_KEY in .env for live rates)")

    # Build synthetic DataFrame matching FRED column names
    np.random.seed(0)
    dates = pd.bdate_range("2022-01-01", "2025-01-15")
    n = len(dates)
    noise = lambda std: np.cumsum(np.random.normal(0, std, n))

    fred_df = pd.DataFrame({
        "sofr":           np.clip(5.3 + noise(0.02), 1.0, 8.0),
        "sofr_30d_avg":   np.clip(5.28 + noise(0.02), 1.0, 8.0),
        "sofr_90d_avg":   np.clip(5.27 + noise(0.015), 1.0, 8.0),
        "sofr_180d_avg":  np.clip(5.25 + noise(0.01), 1.0, 8.0),
        "t_3m":           np.clip(5.32 + noise(0.025), 1.0, 8.0),
        "t_1y":           np.clip(5.0 + noise(0.03), 1.0, 8.0),
        "t_2y":           np.clip(4.7 + noise(0.025), 1.0, 8.0),
        "t_5y":           np.clip(4.5 + noise(0.02), 1.0, 8.0),
        "t_10y":          np.clip(4.3 + noise(0.015), 1.0, 8.0),
    }, index=dates)
    fred_df.index.name = "date"
    print(f"   Generated {len(fred_df)} rows, {len(fred_df.columns)} series")


# ── 2. Curve construction ─────────────────────────────────────────

print("\n[2] Building SOFR OIS curve …")
from data.curve import SOFRCurveBuilder, CurveAnalytics

builder = SOFRCurveBuilder()
curve = builder.build(fred_df, method="cubic_spline")

print(f"\n   Curve date: {curve.date}")
print(f"   Fitting method: {curve.method}")
print(f"   Number of pillars: {len(curve.pillars)}")
print("\n   Key rates:")
for tenor, label in [(0.25, "3m"), (1.0, "1y"), (2.0, "2y"), (5.0, "5y")]:
    if curve.tenors[-1] >= tenor:
        print(f"     SOFR OIS {label:>3}: {curve.rate_at(tenor)*100:.4f}%")


# ── 3. Forward rates ──────────────────────────────────────────────

print("\n[3] Forward rate grid:")
analytics = CurveAnalytics()
fwd_grid = analytics.forward_rates_grid(curve)
print(fwd_grid.to_string())


# ── 4. Spreads & curve regime ─────────────────────────────────────

print("\n[4] Key spreads (bps):")
spreads = analytics.key_spreads(curve)
for label, bps in spreads.items():
    bar = "▲" if bps > 0 else "▼"
    print(f"     {label:>8}: {bps:+.1f} bps  {bar}")

print("\n   Curve regime:")
slope = analytics.curve_slope(curve)
for k, v in slope.items():
    print(f"     {k:<15}: {v}")


# ── 5. DV01 exposure ──────────────────────────────────────────────

print("\n[5] DV01 Ladder (sample portfolio):")
positions = {
    "SR3H5_long":  (0.21, 10_000_000),
    "SR3M5_long":  (0.46,  5_000_000),
    "SR3Z5_short": (0.96, -8_000_000),
    "SR3H6_short": (1.21, -5_000_000),
}
dv01_df = analytics.dv01_ladder(curve, positions)
print(dv01_df.to_string(index=True))


# ── 6. Scenario P&L ───────────────────────────────────────────────

print("\n[6] Scenario P&L ($):")
pnl = analytics.scenario_pnl(curve, positions)
print(pnl["TOTAL"].to_string())


# ── 7. Historical curves ──────────────────────────────────────────

print("\n[7] Building weekly curve history (last 6 months) …")
recent_df = fred_df.iloc[-130:]  # ~6 months of daily data
history = builder.build_history(recent_df, freq="W")
spread_history = analytics.historical_spreads(history)
zscores = analytics.spread_zscores(spread_history, window=10)

print(f"\n   Built {len(history)} weekly curves")
print(f"\n   Current 2s5s spread z-score: {zscores['2s5s'].iloc[-1]:.2f}σ")
print(f"   Current 3m2y spread z-score: {zscores['3m2y'].iloc[-1]:.2f}σ")

extreme = zscores.iloc[-1].abs() > 1.5
if extreme.any():
    print("\n   ⚡ Elevated z-scores (>1.5σ):")
    for label in extreme[extreme].index:
        print(f"     {label}: {zscores[label].iloc[-1]:.2f}σ  →  potential strategy opportunity")
else:
    print("\n   Spreads within normal range.")


# ── 8. Shock scenarios ────────────────────────────────────────────

print("\n[8] Yield curve shock scenarios:")
for kind, label in [("parallel", "Parallel +25bp"), ("flattener", "Bull flattener +25bp"),
                    ("steepener", "Bear steepener +25bp")]:
    shocked = curve.apply_shock(25, kind=kind)
    print(f"\n   {label}:")
    for tenor, t_label in [(0.25, "3m"), (2.0, "2y"), (5.0, "5y")]:
        orig  = curve.rate_at(tenor) * 100
        shock = shocked.rate_at(tenor) * 100
        diff  = (shock - orig) * 100
        print(f"     {t_label}: {orig:.3f}% → {shock:.3f}%  ({diff:+.1f}bps)")


print("\n" + "=" * 60)
print("Phase 1 complete. Ready for Phase 2: RAG Pipeline.")
print("=" * 60)
