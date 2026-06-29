"""
analytics/validators.py
========================
Deterministic validation and sanitisation for all agent outputs.

This module contains NO LLM code.  It is the last layer of defence before
any parsed LLM dict is turned into a dataclass (CurveSignal, TradingStrategy,
RiskReport, MacroContext).

Why this exists
---------------
LLMs hallucinate field names, swap signs, omit required keys, or return
values outside legal ranges.  Rather than sprinkling defensive .get() calls
across every agent, all validation lives here so agents stay clean.

Usage
-----
    from analytics.validators import (
        validate_signal_list,
        validate_strategy_list,
        validate_risk_dict,
        validate_macro_dict,
    )

    # MarketStructureAgent
    raw_signals = parsed.get("signals", [])
    clean_signals = validate_signal_list(raw_signals, key_spreads=key_spreads)

    # StrategyAgent
    raw_strategies = parsed.get("strategies", [])
    clean_strategies = validate_strategy_list(raw_strategies)

    # RiskAgent
    clean_risk = validate_risk_dict(parsed, dv01_source=dv01, vol_source=vol)

    # MacroAgent
    clean_macro = validate_macro_dict(parsed)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants / allowed values
# ---------------------------------------------------------------------------

_VALID_DIRECTIONS   = {"long", "short", "neutral"}
_VALID_REGIMES      = {"normal", "flat", "steep", "inverted", "flat/slightly inverted"}
_VALID_OUTLOOKS     = {"bullish", "bearish", "neutral", "uncertain"}
_VALID_VOL_REGIMES  = {"low", "normal", "elevated", "high"}
_KNOWN_SPREADS      = {"3m2y", "3m5y", "2s5s", "2s10s", "3m10y", "5s10s", "1y2y"}

# Spread labels that the LLM commonly renames — map back to canonical form.
_SPREAD_ALIASES: Dict[str, str] = {
    "2y vs 10y":   "2s10s",
    "2y_10y":      "2s10s",
    "2y-10y":      "2s10s",
    "3m_2y":       "3m2y",
    "3m-2y":       "3m2y",
    "2s_5s":       "2s5s",
    "2s-5s":       "2s5s",
    "3m5y":        "3m5y",
    "3m_5y":       "3m5y",
}


# ---------------------------------------------------------------------------
# Signal validators
# ---------------------------------------------------------------------------

def validate_signal_list(
    raw: List[Any],
    key_spreads: Optional[Dict[str, float]] = None,
    threshold: float = 1.5,
) -> List[dict]:
    """
    Validate and sanitise a list of raw signal dicts from LLM output.

    Filters:
    - Non-dict items are dropped.
    - Missing or invalid spread_label is corrected via alias map or dropped.
    - direction normalised to {"long", "short", "neutral"}.
    - zscore outside (−10, +10) is clamped and a warning is logged.
    - current_bps filled from key_spreads when missing.
    - confidence clamped to [0, 1].
    - Signals with |zscore| < threshold are dropped.

    Returns a deduplicated list (same spread_label appears at most once,
    keeping the entry with the largest |zscore|).
    """
    if not isinstance(raw, list):
        logger.warning("validate_signal_list: expected list, got %s", type(raw))
        return []

    cleaned: Dict[str, dict] = {}  # spread_label → best signal

    for item in raw:
        if not isinstance(item, dict):
            continue

        label = _normalise_spread_label(item.get("spread_label", ""))
        if not label:
            logger.debug("Signal dropped — unrecognised spread_label: %r", item.get("spread_label"))
            continue

        z = _safe_float(item.get("zscore"), default=0.0)
        if abs(z) > 10.0:
            logger.warning("zscore %f out of range for %s — clamping", z, label)
            z = max(-10.0, min(10.0, z))

        if abs(z) < threshold:
            continue

        direction = _normalise_direction(item.get("direction", ""))

        bps = _safe_float(
            item.get("current_bps"),
            default=key_spreads.get(label) if key_spreads else None,
        )

        confidence = _clamp_float(item.get("confidence", 0.5), 0.0, 1.0)

        signal = {
            "name":          str(item.get("name", f"{label} Mean Reversion")),
            "spread_label":  label,
            "current_bps":   round(float(bps), 2) if bps is not None else 0.0,
            "zscore":        round(z, 3),
            "direction":     direction,
            "macro_aligned": bool(item.get("macro_aligned", True)),
            "rationale":     str(item.get("rationale", "")),
            "confidence":    round(confidence, 2),
        }

        # Keep the signal with the largest |zscore| when duplicates exist.
        existing = cleaned.get(label)
        if existing is None or abs(z) > abs(existing["zscore"]):
            cleaned[label] = signal

    return list(cleaned.values())


# ---------------------------------------------------------------------------
# Strategy validators
# ---------------------------------------------------------------------------

def validate_strategy_list(
    raw: List[Any],
    max_dv01: float = 50_000.0,
) -> List[dict]:
    """
    Validate and sanitise a list of raw strategy dicts from LLM output.

    Filters:
    - Non-dict items dropped.
    - name / description filled with sensible defaults if missing.
    - direction normalised.
    - instruments must be a non-empty list of non-empty strings.
    - dv01_target capped at max_dv01 and floored at 100.
    - confidence clamped to [0, 1].
    - time_horizon normalised.
    """
    if not isinstance(raw, list):
        logger.warning("validate_strategy_list: expected list, got %s", type(raw))
        return []

    result = []
    for item in raw:
        if not isinstance(item, dict):
            continue

        instruments = _validate_instruments(item.get("instruments", []))
        if not instruments:
            logger.debug("Strategy dropped — no valid instruments: %r", item.get("instruments"))
            continue

        direction   = _normalise_direction(item.get("direction", "neutral"))
        confidence  = _clamp_float(item.get("confidence", 0.65), 0.0, 1.0)
        dv01_target = _clamp_float(
            _safe_float(item.get("dv01_target"), default=1000.0),
            minimum=100.0, maximum=max_dv01,
        )
        horizon     = _normalise_horizon(item.get("time_horizon", "1m"))

        result.append({
            "name":             str(item.get("name", "Strategy")),
            "description":      str(item.get("description", "")),
            "direction":        direction,
            "instruments":      instruments,
            "entry_rationale":  str(item.get("entry_rationale", "")),
            "risk_rationale":   str(item.get("risk_rationale", "")),
            "dv01_target":      round(dv01_target, 2),
            "confidence":       round(confidence, 2),
            "macro_aligned":    bool(item.get("macro_aligned", True)),
            "time_horizon":     horizon,
        })

    return result


# ---------------------------------------------------------------------------
# Risk dict validator
# ---------------------------------------------------------------------------

def validate_risk_dict(
    parsed: Dict[str, Any],
    dv01_source: Optional[Dict[str, Any]] = None,
    vol_source: Optional[Dict[str, Any]] = None,
) -> dict:
    """
    Return a sanitised risk dict, preferring authoritative analytics sources
    over LLM-returned values for all numerical fields.

    Rules
    -----
    - net_dv01 / dv01_by_tenor always come from dv01_source when available.
    - move_index always comes from vol_source when available.
    - vol_regime is derived from move_index (not LLM-returned).
    - risk_flags is a list of non-empty strings.
    - position_sizing must not contain numerical DV01/vol/scenario values.
    """
    result: dict = {}

    # -- Numerical values: analytics take priority -------------------------
    if dv01_source:
        result["net_dv01"]      = float(dv01_source.get("net_dv01", 0.0))
        result["dv01_by_tenor"] = dict(dv01_source.get("dv01_by_tenor", {}))
    else:
        result["net_dv01"]      = _safe_float(parsed.get("net_dv01"), default=0.0)
        result["dv01_by_tenor"] = {}

    if vol_source:
        move = float(vol_source.get("move_index", 100.0))
    else:
        move = _safe_float(parsed.get("move_index"), default=100.0)

    result["move_index"]  = round(move, 2)
    result["vol_regime"]  = _derive_vol_regime(move)

    # -- Interpretation fields: LLM-provided, but sanitised ----------------
    raw_flags = parsed.get("risk_flags", [])
    result["risk_flags"] = [
        str(f) for f in (raw_flags if isinstance(raw_flags, list) else [])
        if str(f).strip()
    ]

    raw_sizing = parsed.get("position_sizing", {})
    result["position_sizing"] = _sanitise_position_sizing(raw_sizing)

    result["raw_analysis"] = str(parsed.get("raw_analysis", ""))

    return result


# ---------------------------------------------------------------------------
# Macro dict validator
# ---------------------------------------------------------------------------

def validate_macro_dict(parsed: Dict[str, Any]) -> dict:
    """
    Validate and normalise a macro dict returned by the LLM.

    - rate_outlook normalised to valid enum values.
    - expected_easing_bps must be numeric; sign must be consistent with outlook.
    - confidence clamped to [0, 1].
    - next_move_probability probabilities must sum to ≈ 1.0; renormalised if not.
    - key_themes / relevant_quotes / source_docs are lists of strings.
    """
    outlook = _normalise_outlook(parsed.get("rate_outlook", "uncertain"))

    easing = _safe_float(parsed.get("expected_easing_bps"), default=0.0)
    # Soft consistency check — log but don't auto-correct (preserves LLM intent)
    if outlook == "bullish" and easing < 0:
        logger.warning("Macro inconsistency: outlook=bullish but easing=%.0f — keeping as-is", easing)
    if outlook == "bearish" and easing > 0:
        logger.warning("Macro inconsistency: outlook=bearish but easing=%.0f — keeping as-is", easing)

    confidence  = _clamp_float(parsed.get("confidence", 0.65), 0.0, 1.0)
    probs       = _normalise_probabilities(parsed.get("next_move_probability", {}))

    return {
        "rate_outlook":         outlook,
        "expected_easing_bps":  round(easing, 1),
        "next_move_probability":probs,
        "key_themes":           _to_str_list(parsed.get("key_themes", [])),
        "relevant_quotes":      _to_str_list(parsed.get("relevant_quotes", [])),
        "source_docs":          _to_str_list(parsed.get("source_docs", [])),
        "confidence":           round(confidence, 2),
        "raw_analysis":         str(parsed.get("raw_analysis", "")),
    }


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp_float(value: Any, minimum: float, maximum: float) -> float:
    v = _safe_float(value, default=minimum)
    return max(minimum, min(maximum, v))


def _normalise_direction(raw: Any) -> str:
    s = str(raw).lower().strip()
    if s in _VALID_DIRECTIONS:
        return s
    # common LLM variations
    if s in {"buy", "receive", "payer_long"}:
        return "long"
    if s in {"sell", "pay", "payer_short"}:
        return "short"
    logger.debug("Unknown direction %r — defaulting to 'neutral'", raw)
    return "neutral"


def _normalise_spread_label(raw: Any) -> str:
    label = str(raw).strip().lower()
    if label in _KNOWN_SPREADS:
        return label
    # Try alias map
    return _SPREAD_ALIASES.get(label, "")


def _normalise_outlook(raw: Any) -> str:
    s = str(raw).lower().strip()
    if s in _VALID_OUTLOOKS:
        return s
    if s in {"hawkish", "hike"}:
        return "bearish"
    if s in {"dovish", "cut"}:
        return "bullish"
    return "uncertain"


def _normalise_horizon(raw: Any) -> str:
    s = str(raw).lower().strip()
    # Accept common formats: 1w, 2w, 1m, 3m, 6m, event-driven, etc.
    valid = {"1w", "2w", "1m", "3m", "6m", "12m", "event-driven"}
    if s in valid:
        return s
    # Map loose descriptions
    if "week" in s:
        return "1w"
    if "month" in s:
        return "1m"
    if "quarter" in s:
        return "3m"
    if "event" in s:
        return "event-driven"
    return "1m"  # safe default


def _validate_instruments(raw: Any) -> List[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    result = []
    for item in raw:
        s = str(item).strip()
        if s:
            result.append(s)
    return result


def _derive_vol_regime(move_index: float) -> str:
    if move_index >= 140:
        return "high"
    if move_index >= 120:
        return "elevated"
    if move_index >= 90:
        return "normal"
    return "low"


def _normalise_probabilities(raw: Any) -> Dict[str, float]:
    defaults = {"cut": 0.55, "hold": 0.43, "hike": 0.02}
    if not isinstance(raw, dict):
        return defaults

    result: Dict[str, float] = {}
    for k in ("cut", "hold", "hike"):
        result[k] = _safe_float(raw.get(k), default=defaults[k])

    total = sum(result.values())
    if total > 0 and abs(total - 1.0) > 0.05:
        logger.debug("Renormalising next_move_probability (sum=%.3f)", total)
        result = {k: round(v / total, 3) for k, v in result.items()}

    return result


def _to_str_list(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        return [raw]
    return []


def _sanitise_position_sizing(raw: Any) -> dict:
    """
    Accept the LLM's position_sizing dict but strip out any entries
    that look like they're repeating DV01/vol numbers (a common LLM error).
    """
    if not isinstance(raw, dict):
        return {}

    _NUMERIC_INDICATORS = {"dv01", "move", "vol", "scenario", "pnl"}

    clean = {}
    for k, v in raw.items():
        key_lower = str(k).lower()
        if any(ind in key_lower for ind in _NUMERIC_INDICATORS):
            logger.debug("Stripping position_sizing key that looks numeric: %r", k)
            continue
        clean[k] = v

    return clean


# ---------------------------------------------------------------------------
# Strategy post-processing helpers (called after validate_strategy_list)
# ---------------------------------------------------------------------------

def validate_strategy_instruments(
    strategies: list[dict],
    mapped_signals: list[dict],
) -> list[dict]:
    """
    Drop strategies whose instruments are not in the mapped signals.

    Prevents hallucinated tickers from reaching TradingStrategy construction.
    """
    valid_instrument_sets = [
        frozenset(sig.get("instruments", [])) for sig in mapped_signals
    ]
    valid_tickers: set[str] = set()
    for sig in mapped_signals:
        valid_tickers.update(sig.get("instruments", []))

    result = []
    for strat in strategies:
        instr = strat.get("instruments", [])
        if not instr:
            logger.debug("validate_strategy_instruments: dropping strategy with no instruments")
            continue
        bad = [t for t in instr if t not in valid_tickers]
        if bad:
            logger.warning(
                "validate_strategy_instruments: dropping strategy %r — "
                "unknown tickers %s", strat.get("name"), bad
            )
            continue
        result.append(strat)
    return result


def remove_duplicate_strategies(strategies: list[dict]) -> list[dict]:
    """
    Remove strategies with duplicate instrument sets.

    Keeps the first occurrence (highest confidence after validate_strategy_list
    sorts by insertion order — upstream ranking is preserved).
    """
    seen: set[frozenset] = set()
    result = []
    for strat in strategies:
        key = frozenset(strat.get("instruments", []))
        if key in seen:
            logger.debug(
                "remove_duplicate_strategies: dropping duplicate %r", strat.get("name")
            )
            continue
        seen.add(key)
        result.append(strat)
    return result