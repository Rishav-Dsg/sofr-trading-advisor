"""
analytics/position_sizer.py
============================
Converts a DV01 target into contract counts, notional amounts, and
a sizing recommendation for each leg of a trade.

No LLM code. The RiskAgent calls these functions with real analytics
inputs; the LLM only writes the sizing commentary.

SR3 Futures conventions
-----------------------
Contract size:  $1,000,000 face value
DV01 per lot:   $25 / bp  (fixed for 3-month SOFR futures)
Tick size:      0.005 (= 0.5 bp) -> $12.50 / tick
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

DV01_PER_CONTRACT:    float = 25.0
CONTRACT_NOTIONAL:    float = 1_000_000.0
MAX_CONTRACTS_PER_LEG: int  = 500
MIN_CONTRACTS:         int  = 1


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LegSize:
    ticker:           str
    side:             str    # "long" | "short"
    contracts:        int
    notional:         float
    dv01_usd:         float  # signed by side
    signed_contracts: int    # positive = long, negative = short


@dataclass
class PositionSize:
    strategy_name:     str
    dv01_target:       float
    vol_scalar:        float   # 1.0 = full, 0.5 = half, etc.
    legs:              List[LegSize]
    net_dv01:          float
    total_notional:    float
    contracts_summary: Dict[str, int]   # {ticker: signed_contracts}
    size_label:        str              # "full" | "half" | "quarter" etc.


# ---------------------------------------------------------------------------
# Vol scaling helpers (used by RiskAgent directly)
# ---------------------------------------------------------------------------

def _vol_scalar(move_index: float) -> float:
    """Derive position scalar from MOVE index."""
    if move_index >= 140: return 0.25   # quarter size — very high vol
    if move_index >= 120: return 0.50   # half size   — elevated vol
    if move_index >= 90:  return 0.75   # three-quarter — slightly elevated
    return 1.00                          # full size   — normal vol


def _size_label(scalar: float) -> str:
    if scalar >= 1.00: return "full"
    if scalar >= 0.75: return "three-quarter"
    if scalar >= 0.50: return "half"
    return "quarter"


# ---------------------------------------------------------------------------
# Core sizing function
# ---------------------------------------------------------------------------

def compute_position_size(
    strategy_name: str,
    dv01_target: float,
    legs: List[dict],
    move_index: float = 100.0,
    vol_override: Optional[float] = None,
) -> PositionSize:
    """
    Compute contract counts and notional for each leg of a strategy.

    Parameters
    ----------
    strategy_name
        Human-readable label, e.g. "Bull Flattener 2s10s".
    dv01_target
        Target portfolio DV01 in $/bp (positive number).
    legs
        List of leg dicts, each with keys:
            ticker  str   — e.g. "SR3H6"
            side    str   — "long" | "short"
            weight  float — relative DV01 weight (default 1.0)
    move_index
        Current MOVE index. Used to derive vol_scalar.
    vol_override
        Explicit scalar in (0, 1]. Bypasses MOVE-based derivation.
    """
    dv01_target = abs(dv01_target)
    scalar      = vol_override if vol_override is not None else _vol_scalar(move_index)
    adj_dv01    = dv01_target * scalar

    total_weight = sum(float(leg.get("weight", 1.0)) for leg in legs) or 1.0
    sized_legs: List[LegSize] = []

    for leg in legs:
        ticker = leg["ticker"]
        side   = leg.get("side", "long")
        weight = float(leg.get("weight", 1.0))

        leg_dv01  = adj_dv01 * (weight / total_weight)
        contracts = max(MIN_CONTRACTS, round(leg_dv01 / DV01_PER_CONTRACT))
        contracts = min(contracts, MAX_CONTRACTS_PER_LEG)

        notional         = contracts * CONTRACT_NOTIONAL
        sign             = 1 if side == "long" else -1
        dv01_signed      = sign * contracts * DV01_PER_CONTRACT
        signed_contracts = sign * contracts

        sized_legs.append(LegSize(
            ticker=ticker, side=side,
            contracts=contracts, notional=notional,
            dv01_usd=dv01_signed, signed_contracts=signed_contracts,
        ))

    net_dv01       = sum(leg.dv01_usd for leg in sized_legs)
    total_notional = sum(leg.notional for leg in sized_legs)
    contracts_summary = {leg.ticker: leg.signed_contracts for leg in sized_legs}

    return PositionSize(
        strategy_name=strategy_name,
        dv01_target=dv01_target,
        vol_scalar=scalar,
        legs=sized_legs,
        net_dv01=round(net_dv01, 2),
        total_notional=total_notional,
        contracts_summary=contracts_summary,
        size_label=_size_label(scalar),
    )


# ---------------------------------------------------------------------------
# Bulk sizing
# ---------------------------------------------------------------------------

def size_all_strategies(
    strategies: List[dict],
    move_index: float = 100.0,
) -> Dict[str, PositionSize]:
    """
    Bulk-size a list of strategy dicts.

    Each dict must have: name, dv01_target, instruments, direction.
    Returns {strategy_name: PositionSize}.
    """
    result: Dict[str, PositionSize] = {}
    for strat in strategies:
        name        = strat.get("name", "Strategy")
        dv01_tgt    = float(strat.get("dv01_target", 1000.0))
        instruments = strat.get("instruments", [])
        direction   = strat.get("direction", "long")
        legs        = _instruments_to_legs(instruments, direction)
        if not legs:
            continue
        result[name] = compute_position_size(
            strategy_name=name,
            dv01_target=dv01_tgt,
            legs=legs,
            move_index=move_index,
        )
    return result


def size_position(
    dv01_target: float,
    instrument_dv01: float = 25.0,
    max_notional: float = 100_000_000,
) -> int:
    """
    Simple contract count from a DV01 target.
    Kept for backward compatibility with existing callers.
    """
    if instrument_dv01 == 0:
        return 0
    contracts = int(dv01_target / instrument_dv01)
    return min(contracts, int(max_notional / CONTRACT_NOTIONAL))


def apply_position_sizing(
    strategy: dict,
    dv01_per_contract: Dict[str, float],
) -> dict:
    """
    Add sized contract counts to a strategy dict.
    Kept for backward compatibility with existing callers.
    """
    sized = strategy.copy()
    sized["contracts"] = {}
    for inst in strategy.get("instruments", []):
        sized["contracts"][inst] = size_position(
            strategy.get("dv01_target", 2500),
            dv01_per_contract.get(inst, 25.0),
        )
    return sized


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _instruments_to_legs(instruments: List[str], direction: str) -> List[dict]:
    if not instruments:
        return []
    if len(instruments) == 1:
        side = direction if direction != "neutral" else "long"
        return [{"ticker": instruments[0], "side": side, "weight": 1.0}]
    if len(instruments) == 2:
        if direction == "short":
            return [
                {"ticker": instruments[0], "side": "short", "weight": 1.0},
                {"ticker": instruments[1], "side": "long",  "weight": 1.0},
            ]
        return [
            {"ticker": instruments[0], "side": "long",  "weight": 1.0},
            {"ticker": instruments[1], "side": "short", "weight": 1.0},
        ]
    # 3+ legs — butterfly
    sides = ["long", "short", "long", "short"]
    return [
        {"ticker": t, "side": sides[i % len(sides)], "weight": 1.0}
        for i, t in enumerate(instruments)
    ]


# ---------------------------------------------------------------------------
# Position scalar
# ---------------------------------------------------------------------------

POSITION_SCALARS = {
    "full":          1.00,
    "three-quarter": 0.75,
    "half":          0.50,
    "quarter":       0.25,
    # underscore variants for robustness
    "three_quarter": 0.75,
}


def position_scalar(position_size: str) -> float:
    """
    Convert a position-size label into a deterministic scalar.

    Examples
    --------
    full           -> 1.00
    half           -> 0.50
    quarter        -> 0.25
    three-quarter  -> 0.75
    """
    return POSITION_SCALARS.get(position_size, 1.0)