"""
StrategyAgent — synthesises all agent outputs into trading strategies.
Uses qwen2.5 with pre-computed analytics from upstream agents.
"""

from __future__ import annotations
import json
import logging
from datetime import datetime

from .base_agent import BaseAgent
from .state import (
    PlatformState,
    TradingStrategy,
    StrategyOutput,
    StrategyDirection,
)

from analytics.confidence import compute_strategy_score, rank_strategies
from analytics.validators import validate_strategy_list, validate_strategy_instruments, remove_duplicate_strategies
from analytics.trade_mapper import map_signals_to_instruments
from analytics.position_sizer import (
    compute_position_size,
    position_scalar
)

logger = logging.getLogger(__name__)


class StrategyAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "strategy"

    @property
    def system_prompt(self) -> str:
        return """
    You are the Senior Portfolio Manager for a SOFR futures trading desk.

    You will receive:

    • Macro outlook
    • Curve signals
    • Risk report
    • Pre-computed instrument mappings

    All numerical analytics have ALREADY been computed.

    Your job is ONLY to synthesize trading ideas.

    ==================================================
    RULES
    ==================================================

    Use ONLY the supplied information.

    NEVER:

    - Invent market data.
    - Invent macro views.
    - Invent curve signals.
    - Invent spreads.
    - Invent instruments.
    - Invent SR3 tickers.
    - Invent volatility.
    - Invent DV01.
    - Invent confidence values.
    - Invent position sizing.

    The analytics engine is the source of truth.

    ==================================================
    INSTRUMENT RULES
    ==================================================

    Use ONLY instruments supplied in the context.

    Every strategy MUST correspond to one of the supplied mapped signals.

    Do NOT create:

    - Treasury futures
    - SOFR swaps
    - Generic "2-year future"
    - Generic "10-year future"
    - Any instrument not present in the supplied mappings

    If no valid mapping exists,
    return an empty strategy list.

    ==================================================
    TRADE RULES
    ==================================================

    Recommend only trades supported by BOTH:

    • Macro outlook
    • Curve signal

    If the risk report indicates elevated volatility,
    explain why smaller sizing is appropriate.

    Do NOT calculate sizing.

    Do NOT calculate confidence.

    Do NOT calculate DV01.

    These are computed automatically by the system.

    ==================================================
    RATIONALE
    ==================================================

    Provide:

    • Entry rationale
    • Risk rationale
    • Short market summary

    Keep explanations concise and professional.

    ==================================================
    RETURN FORMAT
    ==================================================

    Return ONLY valid JSON.

    {
        "strategies": [
            {
                "name": "",
                "description": "",
                "direction": "long|short|neutral",
                "instruments": [],
                "entry_rationale": "",
                "risk_rationale": "",
                "macro_aligned": true,
                "time_horizon": "event-driven|1w|1m|3m|6m|12m"
            }
        ],
        "market_summary": "",
        "action_required": true
    }
"""

    def __init__(self, api_key: str = "", backend: str = ""):
        super().__init__(api_key=api_key, backend=backend)

    def run(self, state: PlatformState) -> PlatformState:
        self.start(state)
        try:
            curve = state.get("curve_analysis")
            risk  = state.get("risk_report")
            macro = state.get("macro_context")

            state.log(self.name, "Generating trading strategies")

            # ── Pre-compute instrument mappings (no LLM) ──────────────
            # Enrich curve signals with their SR3 contract legs so the LLM
            # can reference real tickers instead of inventing them.
            raw_signals = [
                {
                    "spread_label": s.spread_label,
                    "zscore": s.zscore,
                    "direction": s.direction.value,
                    "confidence": s.confidence,
                    "macro_aligned": s.macro_aligned,
                }
                for s in getattr(curve, "signals", [])
            ]
            mapped_signals = map_signals_to_instruments(raw_signals) if raw_signals else []
            trade_lookup = {
                signal["strategy_name"]: signal
                for signal in mapped_signals
            }

            prompt = f"""
Current Context:
Macro Outlook: {macro.rate_outlook.value if macro else 'neutral'} ({getattr(macro, 'expected_easing_bps', 0):.0f}bp expected easing)
Risk: Net DV01 {getattr(risk, 'net_dv01', 0):.0f}, MOVE {getattr(risk, 'move_index', 100)}, Vol={getattr(risk, 'vol_regime', 'normal')}

Pre-computed signals with instrument mappings (use ONLY these instruments):
{json.dumps(mapped_signals, indent=2)}

Rules:
- Use ONLY the instruments listed in the signals above.
- Do NOT invent new tickers.
- Each strategy must map to one of the signals above.
- Do NOT calculate confidence. The system computes confidence automatically.
- Do NOT determine DV01 sizing. The system computes sizing automatically.

Suggest 2-3 executable SOFR futures strategies.

Return ONLY valid JSON:
{{
  "strategies": [
    {{
      "name": "Bull Flattener 2s10s",
      "description": "Long 2s, short 10s",
      "direction": "long",
      "instruments": ["SR3H6", "SR3Z7"],
      "entry_rationale": "...",
      "risk_rationale": "...",
      "dv01_target": 2500,
      "confidence": 0.72,
      "macro_aligned": true,
      "time_horizon": "3m"
    }}
  ],
  "market_summary": "...",
  "action_required": true
}}
"""

            analysis_text = self.chat(messages=[{"role": "user", "content": prompt}])
            parsed = self._parse_json_response(analysis_text)

            if not parsed:
                parsed = self._default_strategies()

            raw_strats = validate_strategy_list(parsed.get("strategies", []))
            raw_strats = validate_strategy_instruments(raw_strats,mapped_signals)
            raw_strats = remove_duplicate_strategies(raw_strats)

            strategies = []
            for s in raw_strats:
                try:
                    mapping = trade_lookup.get(s.get("name"),{})

                    strat = TradingStrategy(
                        name=s["name"],
                        description=s.get("description", ""),
                        direction=StrategyDirection(s["direction"]),
                        trade_id=mapping.get("trade_id", ""),
                        instruments=mapping.get(
                            "instruments",
                            s.get("instruments", []),
                        ),
                        entry_rationale=s.get("entry_rationale", ""),
                        risk_rationale=s.get("risk_rationale", ""),
                        dv01_target=0.0,
                        confidence=float(s.get("confidence", 0.65)),
                        macro_aligned=bool(s.get("macro_aligned", True)),
                        time_horizon=s.get("time_horizon", "3m"),
                    )
                    strategies.append(strat)
                except Exception as e:
                    logger.warning(f"Strategy creation failed: {e}")
                    continue

            # Deterministic scoring and ranking
            move = getattr(risk, "move_index", 100.0) if risk else 100.0
            # risk_penalty = 0.08 if move >= 120 else 0.03 if move >= 90 else 0.0

            # --------------------------------------------------
            # Deterministic scoring and ranking
            # --------------------------------------------------

            for strategy in strategies:

                mapping = trade_lookup.get(
                    strategy.name,
                    {},
                )

                strategy.confidence = compute_strategy_score(
                    signal_confidence=strategy.confidence,
                    macro_confidence=macro.confidence if macro else 0.65,
                    zscore=mapping.get("zscore", 0.0),
                    macro_aligned=strategy.macro_aligned,
                    risk_level=mapping.get("risk_level", "medium"),
                    curve_bucket=mapping.get("curve_bucket", "intermediate"),
                    move_index=risk.move_index if risk else 100.0,
                )

            strategies = rank_strategies(strategies)

            position_sizing = {}
            if risk:
                position_sizing = getattr(
                    risk,
                    "position_sizing",
                    {},
                )
            for strategy in strategies:
                strategy.position_size = position_sizing.get(
                    strategy.trade_id, "full"
                )

                mapping = trade_lookup.get(strategy.name,{})
                max_dv01 = float(mapping.get("max_dv01", 2500))
                strategy.dv01_target = round(max_dv01 * position_scalar(strategy.position_size),2)

            top_strategy = strategies[0] if strategies else None

            output = StrategyOutput(
                strategies=strategies,
                top_strategy=top_strategy,
                market_summary=parsed.get("market_summary", "Curve mean-reversion opportunities detected."),
                action_required=len(strategies) > 0,
                generated_at=datetime.now().isoformat(),
            )

            state["strategy_output"] = output
            state.log(self.name, f"Generated {len(strategies)} strategies | top: {top_strategy.name if top_strategy else 'None'}")
            self.finish(state)

        except Exception as exc:
            self.error(state, exc)
            state["strategy_output"] = StrategyOutput(
                strategies=[],
                top_strategy=None,
                market_summary="Strategy generation failed.",
                action_required=False,
                generated_at=datetime.now().isoformat(),
            )

        return state

    def _safe_direction(self, value: str) -> StrategyDirection:
        try:
            return StrategyDirection(value.lower())
        except Exception:
            return StrategyDirection.NEUTRAL

    def _build_context(self, state: PlatformState) -> str:
        parts = []

        macro = state.get("macro_context")
        if macro:
            parts.append(
                f"""MACRO

Outlook: {macro.rate_outlook.value}
Expected easing: {macro.expected_easing_bps:.0f} bp
Confidence: {macro.confidence:.0%}

Themes:
{json.dumps(macro.key_themes, indent=2)}
"""
            )

        curve = state.get("curve_analysis")
        if curve:
            signal_list = [
                {
                    "name": s.name,
                    "spread_label": s.spread_label,
                    "current_bps": s.current_bps,
                    "zscore": s.zscore,
                    "direction": s.direction.value,
                    "confidence": s.confidence,
                    "rationale": s.rationale,
                }
                for s in curve.signals
            ]
            parts.append(
                f"""CURVE

Regime: {curve.curve_regime}

Key Spreads:
{json.dumps(curve.key_spreads, indent=2)}

Z-Scores:
{json.dumps(curve.zscores, indent=2)}

Signals:
{json.dumps(signal_list, indent=2)}
"""
            )

        risk = state.get("risk_report")

        if risk:
            parts.append(
                f"""RISK

Net DV01: {risk.net_dv01}
MOVE Index: {risk.move_index}
Volatility: {risk.vol_regime}

Risk Flags:
{json.dumps(risk.risk_flags, indent=2)}

Suggested Position Sizing:
{json.dumps(risk.position_sizing, indent=2)}
"""
            )

        return "\n\n".join(parts)

    def _default_strategies(self) -> dict:
        return {
            "strategies": [
                {
                    "name": "Bull Flattener H5-Z5",
                    "description": "Long SR3H5, Short SR3Z5",
                    "direction": "long",
                    "instruments": ["SR3H5", "SR3Z5"],
                    "entry_rationale": "Bullish macro outlook combined with an extreme front-end inversion supports a bull flattener.",
                    "risk_rationale": "Elevated MOVE index suggests trading half-size.",
                    "dv01_target": 2500.0,
                    "confidence": 0.75,
                    "macro_aligned": True,
                    "time_horizon": "3m",
                },
                {
                    "name": "Long SR3H6",
                    "description": "Long deferred SOFR futures to express easing expectations.",
                    "direction": "long",
                    "instruments": ["SR3H6"],
                    "entry_rationale": "Expected Fed easing should benefit deferred contracts.",
                    "risk_rationale": "Use reduced sizing because volatility remains elevated.",
                    "dv01_target": 1200.0,
                    "confidence": 0.67,
                    "macro_aligned": True,
                    "time_horizon": "1m",
                },
                {
                    "name": "Neutral Curve Position",
                    "description": "Stay neutral until curve signals strengthen.",
                    "direction": "neutral",
                    "instruments": ["SR3U5"],
                    "entry_rationale": "Macro and curve signals are not fully aligned.",
                    "risk_rationale": "Avoid aggressive positioning while volatility is elevated.",
                    "dv01_target": 500.0,
                    "confidence": 0.55,
                    "macro_aligned": False,
                    "time_horizon": "1w",
                },
            ],
            "market_summary": (
                "Bullish macro backdrop with elevated volatility. "
                "Curve signals favor gradual positioning using reduced risk."
            ),
            "action_required": True,
        }