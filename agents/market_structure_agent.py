"""
MarketStructureAgent — SOFR yield curve analysis and signal generation.
Prompts kept concise for qwen2.5 local model performance.
"""
from __future__ import annotations
import json
import logging
from datetime import datetime

from .base_agent import BaseAgent
from .state import (
    PlatformState,
    CurveAnalysisOutput,
    CurveSignal,
    StrategyDirection,
)

# NEW ANALYTICS IMPORTS
from analytics.signal_generator import generate_curve_signals
from analytics.confidence import apply_signal_confidences
from analytics.validators import validate_signal_list

logger = logging.getLogger(__name__)

class MarketStructureAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "market"

    @property
    def system_prompt(self) -> str:
        return """
    You are a quantitative SOFR futures curve strategist.

You will receive:

• Macro outlook
• Current SOFR curve
• Curve spreads
• Historical z-scores

Rules

- Use ONLY the supplied data.
- Do NOT invent market values.
- Do NOT rename spreads.
- Keep spread_label EXACTLY as supplied.
- Only generate signals with |z-score| >= 1.5.
- If no spread exceeds the threshold, return an empty signal list.
- Do not create instruments.
- Do not create trades.

Return ONLY valid JSON.

{
  "curve_regime":"normal|flat|steep|inverted",
  "key_spreads":{},
  "zscores":{},
  "signals":[
      {
          "name":"",
          "spread_label":"",
          "current_bps":0,
          "zscore":0,
          "direction":"long|short|neutral",
          "confidence":0,
          "rationale":""
      }
  ],
  "forward_rates":{},
  "raw_analysis":""
}
    """

    def __init__(self, api_key: str = "", curve=None, curve_analytics=None,
                 spread_history=None, backend: str = ""):
        super().__init__(api_key=api_key, backend=backend)
        self.curve = curve
        self.curve_analytics = curve_analytics
        self.spread_history = spread_history

    def run(self, state: PlatformState) -> PlatformState:
        self.start(state)
        try:
            macro = state.get("macro_context")
            macro_view = macro.rate_outlook.value if macro else "unknown"
            macro_conf = macro.confidence if macro else 0.65

            state.log(self.name, "Analysing curve structure and spreads")

            # Get live curve data
            curve_data = json.loads(self._get_curve_data())
            zscores_payload = json.loads(self._get_historical_zscores())

            key_spreads = curve_data.get("key_spreads_bps", {})
            zscores = zscores_payload.get("zscores", {})

            # === DETERMINISTIC SIGNAL GENERATION (NO LLM) ===
            raw_signals = generate_curve_signals(
                key_spreads=key_spreads,
                zscores=zscores,
                threshold=1.5,
                macro_outlook=macro_view,
            )

            # === DETERMINISTIC CONFIDENCE SCORING ===
            raw_signals = apply_signal_confidences(
                raw_signals,
                macro_confidence=macro_conf,
                move_index=100.0,  # Risk agent will refine this later
            )

            # === LLM ONLY WRITES EXPLANATIONS ===
            prompt = f"""
Macro outlook: {macro_view}

Current curve:
{json.dumps(curve_data, indent=2)}

Z-scores:
{json.dumps(zscores_payload, indent=2)}

Pre-computed signals (DO NOT MODIFY core fields):
{json.dumps(raw_signals, indent=2)}

Add rationale for each signal and provide:
- curve_regime
- forward_rates (if estimable)
- raw_analysis
"""

            analysis_text = self.chat(messages=[{"role": "user", "content": prompt}])
            parsed = self._parse_json_response(analysis_text)

            # === VALIDATE & CLEAN SIGNALS ===
            validated_signals = validate_signal_list(raw_signals, key_spreads=key_spreads)

            # Build dataclasses
            signals = []
            for s in validated_signals:
                try:
                    signals.append(
                        CurveSignal(
                            name=s["name"],
                            spread_label=s["spread_label"],
                            current_bps=s["current_bps"],
                            zscore=s["zscore"],
                            direction=StrategyDirection(s["direction"]),
                            rationale=s.get("rationale", ""),
                            confidence=s["confidence"],
                            macro_aligned=s.get("macro_aligned", True),
                        )
                    )
                except Exception:
                    continue

            output = CurveAnalysisOutput(
                curve_regime=parsed.get("curve_regime", "flat/slightly inverted"),
                key_spreads=key_spreads,
                zscores=zscores,
                signals=signals,
                forward_rates=parsed.get("forward_rates", {}),
                raw_analysis=parsed.get("raw_analysis", analysis_text[:800]),
            )

            state["curve_analysis"] = output
            state.log(self.name, f"{len(signals)} signals | regime={output.curve_regime}")
            self.finish(state)

        except Exception as exc:
            self.error(state, exc)
            # fallback
            state["curve_analysis"] = CurveAnalysisOutput(
                curve_regime="flat/slightly inverted",
                key_spreads={"3m2y": -59.0},
                zscores={"3m2y": -2.14},
                signals=[],
                forward_rates={},
                raw_analysis=f"Error: {exc}",
            )
        return state

    def _handle_tool(self, tool_name: str, tool_input: dict) -> str:
        if tool_name == "get_curve_data":
            return self._get_curve_data()
        elif tool_name == "get_historical_zscores":
            return self._get_historical_zscores()
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def _get_curve_data(self) -> str:
        if self.curve and self.curve_analytics:
            try:
                spreads = self.curve_analytics.key_spreads(self.curve)
                slope   = self.curve_analytics.curve_slope(self.curve)
                rates = {
                    label: round(self.curve.rate_at(t) * 100, 4)
                    for label, t in [("3m",0.25),("1y",1.0),("2y",2.0),("5y",5.0)]
                    if self.curve.tenors[-1] >= t
                }
                return json.dumps({
                    "rates_pct": rates,
                    "key_spreads_bps": {k: round(v,2) for k,v in spreads.items()},
                    "regime": slope.get("regime"),
                    "slope_2s5s": slope.get("slope_2s5s"),
                })
            except Exception as exc:
                logger.warning("Live curve data failed: %s", exc)

        return json.dumps({
            "rates_pct": {"3m": 5.31, "1y": 4.97, "2y": 4.72, "5y": 4.48},
            "key_spreads_bps": {"3m2y": -59.0, "3m5y": -83.0, "2s5s": -24.0, "2s10s": -32.0},
            "regime": "flat/slightly inverted",
            "slope_2s5s": -24.0,
            "source": "synthetic",
        })

    def _get_historical_zscores(self) -> str:
        if self.spread_history is not None and self.curve_analytics is not None:
            try:
                zscores = self.curve_analytics.spread_zscores(self.spread_history, window=60)
                latest = zscores.iloc[-1].to_dict()
                return json.dumps({"zscores": {k: round(v,3) for k,v in latest.items()}, "window": 60})
            except Exception as exc:
                logger.warning("Live z-scores failed: %s", exc)

        return json.dumps({
            "zscores": {"3m2y": -2.14, "3m5y": -1.82, "2s5s": -0.73, "2s10s": -1.44},
            "window": 60, "source": "synthetic",
        })

    def _default_curve(self) -> dict:
        return {
            "curve_regime": "flat/slightly inverted",
            "key_spreads": {"3m2y": -59.0, "2s5s": -24.0},
            "zscores": {"3m2y": -2.14, "2s5s": -0.73},
            "signals": [{
                "name": "3m2y Bull Flattener Reversal",
                "spread_label": "3m2y",
                "current_bps": -59.0,
                "zscore": -2.14,
                "direction": "long",
                "rationale": "3m2y at 2.1σ extreme — historically precedes front-end rally.",
                "confidence": 0.76,
            }],
            "forward_rates": {"1y_start 1y_fwd": 4.65},
            "raw_analysis": "Curve is flat/slightly inverted with statistically extreme short-end inversion at -59bps (2.1σ). This historically precedes a bull flattening as rate cuts are priced in.",
        }