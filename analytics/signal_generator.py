"""
analytics/signal_generator.py
==============================
Deterministic curve trading signal generation.

This module contains NO LLM code. It converts curve z-scores into
structured CurveSignal-compatible dicts that the MarketStructureAgent
can consume directly — removing the LLM from the "is this significant?"
decision entirely.

Pipeline change:
    Before:  market_agent -> LLM -> signals
    After:   market_agent -> signal_generator -> signals -> LLM explains them
"""

from __future__ import annotations
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_curve_signals(
    key_spreads: Dict[str, float],
    zscores: Dict[str, float],
    threshold: float = 1.5,
    macro_outlook: Optional[str] = None,
) -> List[dict]:
    """
    Generate deterministic trading signals from spread z-scores.

    Parameters
    ----------
    key_spreads
        Current curve spreads in basis points, e.g. {"3m2y": -59.0, "2s5s": -24.0}.

    zscores
        Rolling z-scores for each spread, e.g. {"3m2y": -2.14, "2s5s": -0.73}.
        Keyed identically to key_spreads.

    threshold
        Absolute z-score required to generate a signal (default 1.5).
        Signals with |z| < threshold are suppressed.

    macro_outlook
        Optional upstream macro bias ("bullish" | "bearish" | "neutral" | "uncertain").
        When supplied, used to compute macro_aligned flag and filter contradictory signals.

    Returns
    -------
    List of signal dicts, each matching the CurveSignal constructor fields:
        name, spread_label, current_bps, zscore, direction, rationale, confidence

    Notes
    -----
    Direction rule: negative z-score → "long" (spread below historical mean,
    mean-reversion play). Positive z-score → "short". This is a standard
    mean-reversion convention; callers can override after the fact.
    """
    signals: List[dict] = []

    for spread_label, z in zscores.items():
        if abs(z) < threshold:
            continue

        current_bps = key_spreads.get(spread_label)
        if current_bps is None:
            continue

        direction = "long" if z < 0 else "short"

        # Determine macro alignment
        macro_aligned = _is_macro_aligned(direction, macro_outlook)

        # Build a concise, templated rationale so the LLM only needs to
        # add colour rather than invent the core facts.
        rationale = _build_rationale(spread_label, current_bps, z, direction)

        signals.append(
            {
                "name":           f"{spread_label} Mean Reversion",
                "spread_label":   spread_label,
                "current_bps":    round(float(current_bps), 2),
                "zscore":         round(float(z), 3),
                "direction":      direction,
                "macro_aligned":  macro_aligned,
                "rationale":      rationale,
                # confidence is intentionally left as a placeholder here;
                # analytics/confidence.py will overwrite it deterministically.
                "confidence":     0.5,
            }
        )

    # Sort by signal strength (largest |z| first) for consistent downstream ordering.
    signals.sort(key=lambda s: abs(s["zscore"]), reverse=True)
    return signals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_macro_aligned(direction: str, macro_outlook: Optional[str]) -> bool:
    """
    Return True when the signal direction is consistent with the macro view.

    Bullish macro (rate cuts expected) → front-end should rally → "long" aligned.
    Bearish macro (rate hikes expected) → front-end should sell off → "short" aligned.
    Neutral / uncertain → treat both directions as aligned (no conflict).
    """
    if macro_outlook is None:
        return True
    outlook = macro_outlook.lower()
    if outlook == "bullish":
        return direction == "long"
    if outlook == "bearish":
        return direction == "short"
    # neutral / uncertain
    return True


def _build_rationale(
    spread_label: str,
    current_bps: float,
    zscore: float,
    direction: str,
) -> str:
    """
    Produce a factual one-sentence rationale from the analytics.

    The LLM can embellish this but the core numbers are already locked in.
    """
    sigma_str = f"{abs(zscore):.1f}σ"
    side = "below" if zscore < 0 else "above"
    action = "rally" if direction == "long" else "sell-off"
    return (
        f"{spread_label} at {current_bps:.0f}bps is {sigma_str} {side} its "
        f"60-day mean; historically this extreme precedes a mean-reversion {action}."
    )