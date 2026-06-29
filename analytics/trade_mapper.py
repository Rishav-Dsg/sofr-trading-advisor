"""
analytics/trade_mapper.py
==========================
Maps yield curve spread labels to concrete SR3 (3-month SOFR) futures legs.
No LLM code. Authoritative source for which contracts implement which spread.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# ---------------------------------------------------------------------------
# Contract universe
# ---------------------------------------------------------------------------

_CONTRACT_EXPIRIES: Dict[str, str] = {
    "SR3H5": "2025-03-17", "SR3M5": "2025-06-16",
    "SR3U5": "2025-09-15", "SR3Z5": "2025-12-15",
    "SR3H6": "2026-03-16", "SR3M6": "2026-06-15",
    "SR3U6": "2026-09-14", "SR3Z6": "2026-12-14",
    "SR3H7": "2027-03-15", "SR3M7": "2027-06-14",
    "SR3U7": "2027-09-13", "SR3Z7": "2027-12-13",
}

_TENOR_MAP: Dict[str, float] = {
    "SR3H5": 0.21, "SR3M5": 0.46, "SR3U5": 0.71, "SR3Z5": 0.96,
    "SR3H6": 1.21, "SR3M6": 1.46, "SR3U6": 1.71, "SR3Z6": 1.96,
    "SR3H7": 2.21, "SR3M7": 2.46, "SR3U7": 2.71, "SR3Z7": 2.96,
}

DV01_PER_CONTRACT: float = 25.0

# spread_label -> (long_leg, short_leg, strategy_name)
# Convention: long the spread = long shorter tenor, short longer tenor
_SPREAD_TO_INSTRUMENTS: Dict[str, Tuple[str, str, str]] = {
    "3m2y":  ("SR3H5", "SR3H6", "Bull Flattener 3m2y"),
    "3m5y":  ("SR3H5", "SR3H7", "Bull Flattener 3m5y"),
    "2s5s":  ("SR3H6", "SR3H7", "2s5s Flattener"),
    "2s10s": ("SR3H6", "SR3Z7", "Bull Flattener 2s10s"),
    "3m10y": ("SR3H5", "SR3Z7", "Bull Flattener 3m10y"),
    "5s10s": ("SR3H7", "SR3Z7", "5s10s Flattener"),
    "1y2y":  ("SR3H6", "SR3H7", "1y2y Calendar Spread"),
}

_SPREAD_METADATA = {
    "3m2y": {
        "trade_id": "FLAT_3M2Y",
        "trade_type": "bull_flattener",
        "curve_bucket": "front_end",
        "max_dv01": 2500,
        "risk_level": "medium",
        "time_horizon": "3m",
    },
    "3m5y": {
        "trade_id": "FLAT_3M5Y",
        "trade_type": "bull_flattener",
        "curve_bucket": "front_end",
        "max_dv01": 2500,
        "risk_level": "medium",
        "time_horizon": "3m",
    },
    "2s5s": {
        "trade_id": "FLAT_2S5S",
        "trade_type": "curve_flattener",
        "curve_bucket": "belly",
        "max_dv01": 2000,
        "risk_level": "low",
        "time_horizon": "1m",
    },
    "2s10s": {
        "trade_id": "FLAT_2S10S",
        "trade_type": "curve_flattener",
        "curve_bucket": "intermediate",
        "max_dv01": 3000,
        "risk_level": "medium",
        "time_horizon": "3m",
    },
    "3m10y": {
        "trade_id": "FLAT_3M10Y",
        "trade_type": "bull_flattener",
        "curve_bucket": "long_end",
        "max_dv01": 3000,
        "risk_level": "high",
        "time_horizon": "6m",
    },
    "5s10s": {
        "trade_id": "FLAT_5S10S",
        "trade_type": "curve_flattener",
        "curve_bucket": "long_end",
        "max_dv01": 2500,
        "risk_level": "medium",
        "time_horizon": "3m",
    },
    "1y2y": {
        "trade_id": "CAL_1Y2Y",
        "trade_type": "calendar",
        "curve_bucket": "belly",
        "max_dv01": 1500,
        "risk_level": "low",
        "time_horizon": "1m",
    },
}

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class InstrumentLeg:
    ticker: str
    side: str
    tenor_yrs: float
    expiry: str
    dv01_per_contract: float = DV01_PER_CONTRACT


@dataclass
class TradeMap:
    spread_label: str
    strategy_name: str
    trade_id: str
    trade_type: str
    curve_bucket: str
    direction: str
    legs: List[InstrumentLeg]
    instruments: List[str]
    max_dv01: float
    risk_level: str
    time_horizon: str
    mapped: bool = True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def map_spread_to_instruments(
    spread_label: str,
    direction: str = "long",
) -> TradeMap:
    """Return SR3 futures legs for a given spread and direction."""
    entry = _SPREAD_TO_INSTRUMENTS.get(spread_label.lower())

    if entry is None:
        return TradeMap(
            spread_label=spread_label,
            strategy_name="Unknown",
            trade_id="UNKNOWN",
            trade_type="unknown",
            curve_bucket="unknown",
            direction=direction,
            legs=[],
            instruments=[],
            max_dv01=0.0,
            risk_level="unknown",
            time_horizon="1m",
            mapped=False,
        )

    long_ticker, short_ticker, strategy_name = entry
    metadata = _SPREAD_METADATA.get(
    spread_label.lower(),
    {
        "trade_id": "UNKNOWN",
        "trade_type": "unknown",
        "curve_bucket": "unknown",
        "max_dv01": 1000,
        "risk_level": "medium",
        "time_horizon": "1m",
    },
)

    if direction == "short":
        legs = [_make_leg(long_ticker, "short"), _make_leg(short_ticker, "long")]
    else:
        legs = [_make_leg(long_ticker, "long"), _make_leg(short_ticker, "short")]

    return TradeMap(
    spread_label=spread_label,
    strategy_name=strategy_name,
    trade_id=metadata["trade_id"],
    trade_type=metadata["trade_type"],
    curve_bucket=metadata["curve_bucket"],
    direction=direction,
    legs=legs,
    instruments=[leg.ticker for leg in legs],
    max_dv01=metadata["max_dv01"],
    risk_level=metadata["risk_level"],
    time_horizon=metadata["time_horizon"],
    mapped=True
)


def map_signals_to_instruments(signals: list) -> list:
    """
    Enrich a list of signal dicts with SR3 instrument mappings.

    Accepts dicts with either 'spread_label' or 'spread' as the key.
    Adds 'instruments', 'strategy_name', and 'trade_mapped' to each.
    """
    enriched = []
    for sig in signals:
        label = sig.get("spread_label", sig.get("spread", ""))
        direction = sig.get("direction", "long")
        trade = map_spread_to_instruments(label, direction)
        enriched.append({
            **sig,
            "trade_id": trade.trade_id,
            "trade_type": trade.trade_type,
            "curve_bucket": trade.curve_bucket,
            "strategy_name": trade.strategy_name,
            "instruments":   trade.instruments,
            "max_dv01": trade.max_dv01,
            "risk_level": trade.risk_level,
            "time_horizon": trade.time_horizon,
            "trade_mapped":  trade.mapped,
        })
    return enriched


def available_spreads() -> List[str]:
    return list(_SPREAD_TO_INSTRUMENTS.keys())


def available_contracts() -> List[str]:
    return list(_CONTRACT_EXPIRIES.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_leg(ticker: str, side: str) -> InstrumentLeg:
    return InstrumentLeg(
        ticker=ticker,
        side=side,
        tenor_yrs=_TENOR_MAP.get(ticker, 0.0),
        expiry=_CONTRACT_EXPIRIES.get(ticker, ""),
        dv01_per_contract=DV01_PER_CONTRACT,
    )