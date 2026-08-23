"""
RiskAgent — DV01 exposure, volatility monitoring and scenario analysis.

Change: position_sizing now comes from position_sizer.py (deterministic)
        instead of the LLM. The LLM only writes risk_flags and raw_analysis.
"""
from __future__ import annotations

import json
import logging

from .base_agent import BaseAgent
from .state import PlatformState, RiskReport
from analytics.validators import validate_risk_dict
from analytics.position_sizer import compute_position_size, _vol_scalar, _size_label
from analytics.trade_mapper import map_spread_to_instruments

logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):

    @property
    def name(self) -> str:
        return "risk"

    @property
    def system_prompt(self) -> str:
        return """You are the Head Risk Manager for a SOFR futures trading desk.

You will receive pre-computed portfolio analytics (DV01, volatility, scenario P&L).

Rules:
- NEVER invent or modify the supplied numbers.
- ONLY produce: risk_flags and raw_analysis.
- Do NOT include position_sizing in your response (it is computed separately).

Return ONLY valid JSON:
{
    "risk_flags": [],
    "raw_analysis": ""
}"""

    def __init__(self, api_key: str = "", curve=None, curve_analytics=None, rate_history=None, backend: str = ""):
        super().__init__(api_key=api_key, backend=backend)
        self.curve = curve
        self.curve_analytics = curve_analytics
        self.rate_history = rate_history  # pd.Series of a short rate over time, for realized vol

    def run(self, state: PlatformState) -> PlatformState:
        self.start(state)
        try:
            macro = state.get("macro_context")
            curve = state.get("curve_analysis")

            macro_summary = (
                f"{macro.rate_outlook.value}, {macro.expected_easing_bps:.0f}bp expected easing"
                if macro else "unknown"
            )
            curve_summary = (
                f"{len(curve.signals)} signals, regime={curve.curve_regime}"
                if curve else "No curve analysis"
            )

            state.log(self.name, "Running DV01, volatility and scenario analysis")

            # ── Step 1: All numbers come from analytics ───────────
            dv01     = json.loads(self._get_dv01_ladder())
            vol      = json.loads(self._get_vol_metrics())
            scenario = json.loads(self._run_scenario_simulation())

            move_index = float(vol.get("move_index", 128.4))
            vol_regime = vol.get("vol_regime") or _derive_vol_regime(move_index)

            # ── Step 2: Deterministic position sizing ─────────────
            position_sizing = self._compute_position_sizing(curve, move_index)

            # ── Step 3: LLM writes flags and commentary only ──────
            prompt = f"""Macro Outlook: {macro_summary}
Curve Summary: {curve_summary}

Portfolio DV01:
{json.dumps(dv01, indent=2)}

Volatility Metrics:
{json.dumps(vol, indent=2)}

Scenario P&L:
{json.dumps(scenario, indent=2)}

Identify any risk flags (e.g. concentration, elevated vol, macro misalignment).
Write a brief portfolio commentary.

Return ONLY valid JSON:
{{
    "risk_flags": [],
    "raw_analysis": ""
}}"""

            analysis_text = self.chat(messages=[{"role": "user", "content": prompt}])
            parsed = self._parse_json_response(analysis_text) or {}
            parsed = validate_risk_dict(parsed, dv01_source=dv01, vol_source=vol)

            report = RiskReport(
                # Analytics — always authoritative
                net_dv01=float(dv01.get("net_dv01", 0.0)),
                dv01_by_tenor=dv01.get("dv01_by_tenor", {}),
                move_index=move_index,
                scenario_pnl=scenario.get("scenario_pnl", {}),
                vol_regime=vol_regime,
                # Deterministic sizing — not from LLM
                position_sizing=position_sizing,
                # LLM interpretation only
                risk_flags=parsed.get("risk_flags", []),
                raw_analysis=parsed.get("raw_analysis", analysis_text[:500]),
            )

            state["risk_report"] = report
            state.log(self.name,
                f"net_dv01=${report.net_dv01:,.0f}, "
                f"vol={report.vol_regime}, "
                f"flags={len(report.risk_flags)}")
            self.finish(state)

        except Exception as exc:
            self.error(state, exc)
            state["risk_report"] = RiskReport(
                net_dv01=0.0, dv01_by_tenor={}, vol_regime="elevated",
                move_index=128.4, scenario_pnl={}, risk_flags=[],
                position_sizing={}, raw_analysis=str(exc),
            )
        return state

    # ── Position sizing (deterministic) ──────────────────────────
    def _compute_position_sizing(
    self,
    curve,
    move_index: float,
) -> dict:
        """
        Compute deterministic position sizing keyed by trade_id.

        Example:
        {
            "FLAT_2S10S": "half",
            "FLAT_5S10S": "half"
        }
        """

        if curve is None or not curve.signals:
            return {}

        scalar = _vol_scalar(move_index)
        label = _size_label(scalar)

        sizing = {}

        for signal in curve.signals:

            trade = map_spread_to_instruments(
                signal.spread_label,
                signal.direction.value,
            )

            if trade.mapped:

                sizing[trade.trade_id] = label

        return sizing

    # ── Analytics methods ─────────────────────────────────────────

    def _get_dv01_ladder(self) -> str:
        default_positions = {
            "SR3H5_long":  (0.21,  10_000_000),
            "SR3M5_long":  (0.46,   5_000_000),
            "SR3U5_long":  (0.71,   7_500_000),
            "SR3Z5_short": (0.96,  -8_000_000),
            "SR3H6_short": (1.21,  -5_000_000),
        }

        if self.curve and self.curve_analytics:
            try:
                result = self.curve_analytics.dv01_ladder_fast(self.curve, default_positions)
                logger.debug("DV01 ladder: %s", result)
                return json.dumps({
                    "dv01_by_tenor": result["dv01_by_position"],
                    "net_dv01": result["net_dv01"],
                })
            except Exception as exc:
                logger.warning("Live DV01 failed: %s", exc)

        return json.dumps({
            "dv01_by_tenor": {
                "SR3H5_long": 820.0, "SR3M5_long": 460.0, "SR3U5_long": 712.0,
                "SR3Z5_short": -960.0, "SR3H6_short": -605.0,
            },
            "net_dv01": 427.0,
            "source": "synthetic",
        })

    def _get_vol_metrics(self) -> str:
        if self.rate_history is not None:
            try:
                from analytics.volatility import compute_vol_metrics
                result = compute_vol_metrics(self.rate_history)
                if result:
                    return json.dumps({
                        # "move_index" kept for backward compatibility with
                        # RiskReport.move_index and downstream consumers —
                        # this is realized vol, NOT the ICE BofA MOVE index
                        # (unavailable via FRED). See analytics/volatility.py.
                        "move_index": result["realized_vol_bps"],
                        "realized_vol_bps": result["realized_vol_bps"],
                        "vol_percentile": result["vol_percentile"],
                        "vol_regime": result["vol_regime"],
                        "source": "realized",
                        "interpretation": (
                            f"Realized {result['window_days']}-day rate volatility is "
                            f"{result['realized_vol_bps']:.1f}bps annualized "
                            f"({result['vol_percentile']:.0f}th percentile of trailing "
                            f"history) — regime: {result['vol_regime']}."
                        ),
                    })
            except Exception as exc:
                logger.warning("Realized vol computation failed: %s", exc)

        return json.dumps({
            "move_index": 128.4,
            "vol_regime": "elevated",
            "sofr_1m_vol_bps": 14.2,
            "source": "synthetic",
            "interpretation": "MOVE at 128 is elevated — warrants smaller position sizes.",
        })

    def _run_scenario_simulation(self) -> str:
        net_dv01 = -351.98
        results = {}
        for shock in [-50, -25, -10, 0, 10, 25, 50]:
            key = f"{shock:+d}bp" if shock != 0 else "Base"
            results[key] = round(-net_dv01 * shock, 0)

        if self.curve and self.curve_analytics:
            try:
                positions = {"long_2y": (2.0, 10_000_000)}
                pnl = self.curve_analytics.scenario_pnl_fast(self.curve, positions)
                results = {name: data["total"] for name, data in pnl.items()}
            except Exception:
                pass

        return json.dumps({"scenario_pnl": results})


def _derive_vol_regime(move_index: float) -> str:
    if move_index >= 140: return "high"
    if move_index >= 120: return "elevated"
    if move_index >= 90:  return "normal"
    return "low"