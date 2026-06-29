"""
Shared state and base types for the SOFR multi-agent system.

LangGraph passes a single mutable State object between all agents.
Each agent reads what it needs and writes its outputs back to State.

State flow:
    Orchestrator
        → MacroAgent       (RAG over Fed docs → macro_context)
        → MarketStructureAgent (curve analysis → curve_signals)
        → RiskAgent        (DV01 / vol → risk_report)
        → StrategyAgent    (synthesise all → strategies)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Optional
import operator


# ── Enums ────────────────────────────────────────────────────────

class AgentStatus(str, Enum):
    IDLE       = "idle"
    RUNNING    = "running"
    DONE       = "done"
    ERROR      = "error"


class RateOutlook(str, Enum):
    BULLISH   = "bullish"    # rates falling  → long futures
    BEARISH   = "bearish"    # rates rising   → short futures
    NEUTRAL   = "neutral"
    UNCERTAIN = "uncertain"


class StrategyDirection(str, Enum):
    LONG    = "long"
    SHORT   = "short"
    NEUTRAL = "neutral"


# ── Core data types ──────────────────────────────────────────────

@dataclass
class MacroContext:
    """
    Output of MacroAgent — synthesised Fed policy view.
    """

    rate_outlook: RateOutlook = RateOutlook.UNCERTAIN

    # Forward-looking policy expectations
    expected_easing_bps: float = 0.0

    next_move_probability: dict[str, float] = field(default_factory=dict)

    key_themes: list[str] = field(default_factory=list)

    relevant_quotes: list[str] = field(default_factory=list)

    source_docs: list[str] = field(default_factory=list)

    confidence: float = 0.0

    raw_analysis: str = ""             # full LLM narrative


@dataclass
class CurveSignal:
    """A single curve-based trading signal."""
    name: str                              # e.g. "2s5s bull-flattener"
    spread_label: str                      # e.g. "2s5s"
    current_bps: float                     # current spread level
    zscore: float                          # rolling z-score
    direction: StrategyDirection
    rationale: str
    confidence: float                      # 0–1
    macro_aligned: bool = True             # FIX: was missing — caused silent TypeError → 0 signals


@dataclass
class CurveAnalysisOutput:
    """Output of MarketStructureAgent."""
    curve_regime: str                      # "normal" | "inverted" | "flat" | "steep"
    key_spreads: dict[str, float]          # {label: bps}
    zscores: dict[str, float]             # {label: z}
    signals: list[CurveSignal]
    forward_rates: dict[str, float]        # {label: rate%}
    raw_analysis: str


@dataclass
class RiskReport:
    """Output of RiskAgent."""
    net_dv01: float                        # $ per bp, portfolio level
    dv01_by_tenor: dict[str, float]        # {tenor_label: dv01_usd}
    vol_regime: str                        # "low" | "normal" | "elevated" | "high"
    move_index: float                      # MOVE proxy
    scenario_pnl: dict[str, float]        # {scenario_name: total_pnl}
    risk_flags: list[str]                  # e.g. ["DV01 exceeds limit"]
    position_sizing: dict[str, float]     # {strategy_label: recommended_notional}
    raw_analysis: str


@dataclass
class TradingStrategy:
    """A single actionable strategy from StrategyAgent."""
    name: str
    description: str
    direction: StrategyDirection
    instruments: list[str]                 # e.g. ["SR3H5", "SR3Z5"]
    entry_rationale: str
    risk_rationale: str
    dv01_target: float
    confidence: float                      # 0–1
    macro_aligned: bool                    # consistent with macro view?
    time_horizon: str                      # "event-driven" | "1w" | "1m" | "3m"
    position_size: str = "full"
    trade_id: str = ""

@dataclass
class StrategyOutput:
    """Output of StrategyAgent — final platform output."""
    strategies: list[TradingStrategy]
    top_strategy: Optional[TradingStrategy]
    market_summary: str
    action_required: bool
    generated_at: str


# ── LangGraph shared state ───────────────────────────────────────

class PlatformState(dict):
    """
    Typed dict passed between all LangGraph nodes.

    Using plain dict (not TypedDict) so LangGraph can merge
    partial updates from each agent cleanly.

    Keys:
        run_date        str           — YYYY-MM-DD
        query           str           — user query or "auto"
        messages        list          — agent log messages (append-only)

        macro_context   MacroContext  — set by MacroAgent
        curve_analysis  CurveAnalysisOutput — set by MarketStructureAgent
        risk_report     RiskReport    — set by RiskAgent
        strategy_output StrategyOutput — set by StrategyAgent

        agent_statuses  dict[str, AgentStatus]
        errors          list[str]     — non-fatal errors
    """

    @classmethod
    def initial(cls, run_date: str, query: str = "auto") -> "PlatformState":
        state = cls()
        state["run_date"]       = run_date
        state["query"]          = query
        state["generated_at"]   = None
        state["messages"]       = []
        state["macro_context"]  = None
        state["curve_analysis"] = None
        state["risk_report"]    = None
        state["strategy_output"] = None
        state["agent_statuses"] = {
            "macro":    AgentStatus.IDLE,
            "market":   AgentStatus.IDLE,
            "risk":     AgentStatus.IDLE,
            "strategy": AgentStatus.IDLE,
        }
        state["errors"] = []
        return state

    def log(self, agent: str, message: str) -> None:
        self["messages"].append(f"[{agent}] {message}")

    def set_status(self, agent: str, status: AgentStatus) -> None:
        self["agent_statuses"][agent] = status

    def add_error(self, agent: str, error: str) -> None:
        self["errors"].append(f"{agent}: {error}")