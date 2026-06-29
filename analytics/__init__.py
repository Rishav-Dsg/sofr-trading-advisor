"""
analytics/
==========
Deterministic analytics layer for the SOFR Trading Intelligence Platform.
"""

from .signal_generator import generate_curve_signals
from .confidence import (
    compute_signal_confidence,
    compute_strategy_score,
    apply_signal_confidences,
    rank_strategies,
    clamp,
)
from .validators import (
    validate_signal_list,
    validate_strategy_list,
    validate_risk_dict,
    validate_macro_dict,
)
# trade_mapper and position_sizer already existed or are imported elsewhere

__all__ = [
    "generate_curve_signals",
    "compute_signal_confidence",
    "compute_strategy_score",
    "apply_signal_confidences",
    "rank_strategies",
    "clamp",
    "validate_signal_list",
    "validate_strategy_list",
    "validate_risk_dict",
    "validate_macro_dict",
]