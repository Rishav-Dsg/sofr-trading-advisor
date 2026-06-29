"""
analytics/confidence.py
========================
Deterministic confidence scoring for curve signals and trading strategies.

This module contains NO LLM code. It replaces the LLM-returned `confidence`
field with a mathematically reproducible score so the same data always
produces the same number.

Integration points
------------------
1. MarketStructureAgent — after calling signal_generator.generate_curve_signals(),
   overwrite each signal's "confidence" key:

       from analytics.signal_generator import generate_curve_signals
       from analytics.confidence import compute_signal_confidence

       signals = generate_curve_signals(key_spreads, zscores, macro_outlook=macro_view)
       for sig in signals:
           sig["confidence"] = compute_signal_confidence(
               zscore=sig["zscore"],
               macro_confidence=macro.confidence,
               move_index=risk_move_index,   # pass 100.0 if risk not yet available
               macro_aligned=sig["macro_aligned"],
           )

2. StrategyAgent — after building TradingStrategy objects, re-score and re-sort:

       from analytics.confidence import compute_strategy_score, rank_strategies

       for strategy in strategies:
           strategy.confidence = compute_strategy_score(
               signal_confidence=strategy.confidence,
               macro_aligned=strategy.macro_aligned,
               risk_penalty=_move_penalty(risk.move_index),
           )
       strategies = rank_strategies(strategies)
"""

from __future__ import annotations

from typing import Iterable


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------

def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    """Clamp *value* to [minimum, maximum]."""
    return max(minimum, min(maximum, value))


# ---------------------------------------------------------------------------
# Signal confidence
# ---------------------------------------------------------------------------

def compute_signal_confidence(
    zscore: float,
    macro_confidence: float = 0.65,
    move_index: float = 100.0,
    macro_aligned: bool = True,
) -> float:
    """
    Compute a deterministic [0, 1] confidence score for a single curve signal.

    Score composition
    -----------------
    Base                         0.40  (always present — threshold already passed)
    Statistical significance     0.00 – 0.30  (scales with |zscore| up to 5σ)
    Macro confidence             0.00 – 0.20  (scales with macro.confidence)
    Macro alignment bonus        +0.05 if macro_aligned else 0.00
    Volatility penalty           −0.03 / −0.08 / −0.15 based on MOVE level

    Parameters
    ----------
    zscore
        Z-score of the spread (signed). Only |zscore| matters here.
    macro_confidence
        Confidence returned by MacroAgent (0–1). Defaults to 0.65.
    move_index
        Current MOVE index reading. Used to apply a vol haircut.
    macro_aligned
        True if the signal direction agrees with the macro outlook.

    Returns
    -------
    float in [0, 1], rounded to 2 decimal places.
    """
    score = 0.40

    # Statistical significance — saturates at |z| = 5.0 → +0.30
    score += min(abs(zscore) / 5.0, 0.30)

    # Macro confidence contribution
    score += clamp(macro_confidence) * 0.20

    # Macro alignment bonus
    if macro_aligned:
        score += 0.05

    # Volatility penalty (MOVE index)
    score -= _move_penalty(move_index)

    return round(clamp(score), 2)


def _move_penalty(move_index: float) -> float:
    """Return the volatility haircut for a given MOVE level."""
    if move_index >= 140:
        return 0.15
    if move_index >= 120:
        return 0.08
    if move_index >= 90:
        return 0.03
    return 0.0


# ---------------------------------------------------------------------------
# Strategy score
# ---------------------------------------------------------------------------

def compute_strategy_score(
    signal_confidence: float,
    macro_aligned: bool = True,
    risk_penalty: float = 0.0,
    # Extended parameters (all optional — old callers unaffected)
    macro_confidence: float = 0.65,
    zscore: float = 0.0,
    risk_level: str = "medium",
    curve_bucket: str = "intermediate",
    move_index: float = 100.0,
) -> float:
    """
    Compute an overall [0, 1] strategy score for ranking purposes.

    Score composition
    -----------------
    Base signal confidence             (from upstream compute_signal_confidence)
    Macro alignment bonus  +0.10       if macro_aligned
    Macro confidence boost +0.00–0.05  scales with macro_confidence above 0.65
    Vol penalty            −0.03/−0.08/−0.15  from MOVE index
    risk_penalty           −float      explicit override (legacy callers)

    Parameters
    ----------
    signal_confidence
        Confidence of the underlying curve signal.
    macro_aligned
        True when the strategy direction matches the macro outlook.
    risk_penalty
        Explicit penalty override. When provided alongside move_index,
        the larger of the two is used so scores are never double-penalised.
    macro_confidence
        Macro agent confidence (0–1). Bonus applied above 0.65 baseline.
    zscore
        Signal z-score — used for a small additional strength boost.
    risk_level
        "low" | "medium" | "high" — from trade mapper metadata.
    curve_bucket
        "front" | "intermediate" | "long" — positional risk indicator.
    move_index
        Current MOVE index for volatility penalty.
    """
    score = clamp(signal_confidence)

    # Macro alignment
    if macro_aligned:
        score += 0.10

    # Macro confidence boost (bonus above 0.65 baseline, max +0.05)
    score += min(max(macro_confidence - 0.65, 0.0), 0.05)

    # Z-score strength bonus (very strong signal → tiny extra boost)
    score += min(abs(zscore) / 50.0, 0.03)  # max +0.03 at |z|=1.5

    # Risk level haircut
    if risk_level == "high":
        score -= 0.05
    elif risk_level == "low":
        score += 0.02

    # Vol penalty — take the larger of explicit penalty vs MOVE-derived
    move_penalty = _move_penalty(move_index)
    score -= max(risk_penalty, move_penalty)

    return round(clamp(score), 2)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def rank_strategies(strategies: Iterable) -> list:
    """
    Return strategies sorted strongest → weakest by .confidence attribute.

    Works with any object that has a `confidence` attribute (TradingStrategy, dict).
    """
    def _key(s):
        if isinstance(s, dict):
            return s.get("confidence", 0.0)
        return getattr(s, "confidence", 0.0)

    return sorted(strategies, key=_key, reverse=True)


# ---------------------------------------------------------------------------
# Convenience: bulk-score a list of signal dicts in-place
# ---------------------------------------------------------------------------

def apply_signal_confidences(
    signals: list[dict],
    macro_confidence: float = 0.65,
    move_index: float = 100.0,
) -> list[dict]:
    """
    Overwrite the 'confidence' key on every signal dict in-place and return the list.

    This is a one-liner integration helper for MarketStructureAgent.run():

        signals = apply_signal_confidences(signals, macro.confidence, move_index)
    """
    for sig in signals:
        sig["confidence"] = compute_signal_confidence(
            zscore=float(sig.get("zscore", 0.0)),
            macro_confidence=macro_confidence,
            move_index=move_index,
            macro_aligned=bool(sig.get("macro_aligned", True)),
        )
    return signals