"""
Agent layer tests — runs without an Anthropic API key.

Mocks the Claude client so all agent logic, tool dispatch, state
transitions, and orchestrator graph wiring are fully tested.

    pytest tests/test_agents.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.state import (
    PlatformState, AgentStatus, RateOutlook,
    MacroContext, CurveAnalysisOutput, RiskReport, StrategyOutput,
    TradingStrategy, StrategyDirection,
)
from agents.macro_agent import MacroAgent
from agents.market_structure_agent import MarketStructureAgent
from agents.risk_agent import RiskAgent
from agents.strategy_agent import StrategyAgent
from agents.orchestrator import SOFROrchestrator


# ── Mock helpers ─────────────────────────────────────────────────

MOCK_MACRO_JSON = json.dumps({
    "rate_outlook": "bullish",
    "cuts_expected_2025": 2.0,
    "next_move_probability": {"cut": 0.65, "hold": 0.33, "hike": 0.02},
    "key_themes": [
        "Labor market normalisation",
        "Disinflation on track",
        "Two cuts in H2 2025 as base case",
    ],
    "relevant_quotes": [
        "Waller: two cuts in 2025 remain base case",
        "Powell: time has come for policy to adjust",
    ],
    "source_docs": ["FOMC Minutes January 2025", "Waller speech Jan 2025"],
    "confidence": 0.72,
    "raw_analysis": "Fed communications point to a clear easing bias for 2025.",
})

MOCK_MARKET_JSON = json.dumps({
    "curve_regime": "flat/slightly inverted",
    "key_spreads": {"3m2y": -59.0, "2s5s": -24.0, "2s10s": -32.0},
    "zscores": {"3m2y": -2.14, "2s5s": -0.73, "2s10s": -1.44},
    "signals": [
        {
            "name": "3m2y Bull Flattener Reversal",
            "spread_label": "3m2y",
            "current_bps": -59.0,
            "zscore": -2.14,
            "direction": "long",
            "rationale": "3m2y spread at -59bps is 2.14σ below 60-day mean, "
                         "historically extreme inversion likely to normalise.",
            "confidence": 0.76,
        },
        {
            "name": "SR3H6 Outright Long",
            "spread_label": "1y",
            "current_bps": 0.0,
            "zscore": -1.82,
            "direction": "long",
            "rationale": "H6 futures pricing only 1.5 cuts; macro points to 2+.",
            "confidence": 0.68,
        },
    ],
    "forward_rates": {"1y_start 1y_fwd": 4.65, "2y_start 1y_fwd": 4.28},
    "raw_analysis": "Curve is flat/inverted with statistically extreme short-end inversion.",
})

MOCK_RISK_JSON = json.dumps({
    "net_dv01": 4270.0,
    "dv01_by_tenor": {
        "SR3H5_long": 820.0, "SR3U5_long": 712.0, "SR3H6_short": -605.0,
    },
    "vol_regime": "elevated",
    "move_index": 128.4,
    "scenario_pnl": {
        "-50bp": 213500.0, "-25bp": 106750.0, "0bp": 0.0,
        "+25bp": -106750.0, "+50bp": -213500.0,
    },
    "risk_flags": [],
    "position_sizing": {
        "3m2y_flattener": 8_000_000,
        "SR3H6_long": 5_000_000,
    },
    "raw_analysis": "Portfolio is net long DV01 with elevated vol warranting smaller sizes.",
})

MOCK_STRATEGY_JSON = json.dumps({
    "strategies": [
        {
            "name": "Bull Flattener H5-Z5",
            "description": "Long SR3H5, short SR3Z5 to benefit from front-end rally",
            "direction": "long",
            "instruments": ["SR3H5", "SR3Z5"],
            "entry_rationale": "3m2y at -59bps is 2.1σ extreme; macro points to two cuts.",
            "risk_rationale": "Elevated vol warrants half-size; scenario P&L acceptable.",
            "dv01_target": 2500.0,
            "confidence": 0.76,
            "macro_aligned": True,
            "time_horizon": "3m",
        },
        {
            "name": "FOMC Event Straddle Mar-25",
            "description": "Long straddle on SR3H5 into March FOMC for vol expansion",
            "direction": "neutral",
            "instruments": ["SR3H5"],
            "entry_rationale": "MOVE at 128; event risk into March FOMC elevated.",
            "risk_rationale": "Theta cost manageable; defined max loss.",
            "dv01_target": 500.0,
            "confidence": 0.62,
            "macro_aligned": True,
            "time_horizon": "event-driven",
        },
    ],
    "market_summary": (
        "SOFR curve is flat/inverted with extreme short-end levels. "
        "Macro points to 2 cuts in 2025. Best opportunity is a bull flattener "
        "expressing the thesis that the 3m2y will normalise as cuts are priced in."
    ),
    "action_required": True,
    "top_strategy_index": 0,
})


def make_mock_client(response_json: str):
    """Build a mock Anthropic client that returns a fixed JSON response."""
    mock_client = MagicMock()

    # simulate a non-tool response (stop_reason = end_turn)
    mock_response = MagicMock()
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text=response_json)]

    mock_client.messages.create.return_value = mock_response
    return mock_client


def make_state() -> PlatformState:
    return PlatformState.initial(run_date="2025-01-15", query="auto")


# ── PlatformState tests ──────────────────────────────────────────

class TestPlatformState:

    def test_initial_state(self):
        state = make_state()
        assert state["run_date"] == "2025-01-15"
        assert state["query"] == "auto"
        assert state["macro_context"] is None
        assert state["agent_statuses"]["macro"] == AgentStatus.IDLE

    def test_log_appends(self):
        state = make_state()
        state.log("macro", "started")
        state.log("macro", "done")
        assert len(state["messages"]) == 2
        assert "[macro] started" in state["messages"][0]

    def test_set_status(self):
        state = make_state()
        state.set_status("macro", AgentStatus.RUNNING)
        assert state["agent_statuses"]["macro"] == AgentStatus.RUNNING

    def test_add_error(self):
        state = make_state()
        state.add_error("risk", "DV01 computation failed")
        assert len(state["errors"]) == 1
        assert "risk:" in state["errors"][0]


# ── MacroAgent tests ─────────────────────────────────────────────

class TestMacroAgent:

    @pytest.fixture
    def agent(self):
        a = MacroAgent(api_key="test-key")
        a.client = make_mock_client(MOCK_MACRO_JSON)
        return a

    def test_name(self, agent):
        assert agent.name == "macro"

    def test_run_writes_macro_context(self, agent):
        state = make_state()
        result = agent.run(state)
        assert result["macro_context"] is not None
        mc = result["macro_context"]
        assert isinstance(mc, MacroContext)
        assert mc.rate_outlook == RateOutlook.BULLISH
        assert mc.cuts_expected_2025 == 2.0
        assert mc.confidence == pytest.approx(0.72)

    def test_run_sets_status_done(self, agent):
        state = make_state()
        result = agent.run(state)
        assert result["agent_statuses"]["macro"] == AgentStatus.DONE

    def test_run_logs_message(self, agent):
        state = make_state()
        result = agent.run(state)
        assert any("macro" in m.lower() for m in result["messages"])

    def test_fomc_calendar_tool(self, agent):
        cal_str = agent._get_fomc_calendar()
        cal = json.loads(cal_str)
        assert "meetings" in cal
        assert len(cal["meetings"]) > 0

    def test_search_fed_docs_no_store(self, agent):
        agent.vector_store = None
        result = json.loads(agent._search_fed_docs("rate cuts"))
        assert "error" in result

    def test_fallback_on_bad_json(self):
        agent = MacroAgent(api_key="test-key")
        agent.client = make_mock_client("this is not json at all")
        state = make_state()
        result = agent.run(state)
        # Should still write a MacroContext (fallback)
        assert result["macro_context"] is not None


# ── MarketStructureAgent tests ───────────────────────────────────

class TestMarketStructureAgent:

    @pytest.fixture
    def agent(self):
        a = MarketStructureAgent(api_key="test-key")
        a.client = make_mock_client(MOCK_MARKET_JSON)
        return a

    def test_name(self, agent):
        assert agent.name == "market"

    def test_run_writes_curve_analysis(self, agent):
        state = make_state()
        # Give it a macro context
        state["macro_context"] = MacroContext(
            rate_outlook=RateOutlook.BULLISH,
            cuts_expected_2025=2.0,
        )
        result = agent.run(state)
        ca = result["curve_analysis"]
        assert isinstance(ca, CurveAnalysisOutput)
        assert ca.curve_regime == "flat/slightly inverted"
        assert len(ca.signals) == 2
        assert ca.signals[0].zscore == pytest.approx(-2.14)

    def test_signals_direction(self, agent):
        state = make_state()
        result = agent.run(state)
        ca = result["curve_analysis"]
        assert ca.signals[0].direction == StrategyDirection.LONG

    def test_curve_data_tool_synthetic(self, agent):
        data = json.loads(agent._get_curve_data())
        assert "rates_pct" in data
        assert "key_spreads_bps" in data

    def test_zscores_tool_synthetic(self, agent):
        data = json.loads(agent._get_historical_zscores())
        assert "zscores" in data
        assert "3m2y" in data["zscores"]

    def test_futures_positioning_tool(self, agent):
        data = json.loads(agent._get_futures_positioning())
        assert "SR3H5" in data["contracts"]


# ── RiskAgent tests ──────────────────────────────────────────────

class TestRiskAgent:

    @pytest.fixture
    def agent(self):
        a = RiskAgent(api_key="test-key")
        a.client = make_mock_client(MOCK_RISK_JSON)
        return a

    def test_name(self, agent):
        assert agent.name == "risk"

    def test_run_writes_risk_report(self, agent):
        state = make_state()
        state["macro_context"] = MacroContext(rate_outlook=RateOutlook.BULLISH)
        state["curve_analysis"] = CurveAnalysisOutput(
            curve_regime="flat", key_spreads={}, zscores={},
            signals=[], forward_rates={}, raw_analysis="",
        )
        result = agent.run(state)
        rr = result["risk_report"]
        assert isinstance(rr, RiskReport)
        assert rr.net_dv01 == pytest.approx(4270.0)
        assert rr.vol_regime == "elevated"
        assert rr.move_index == pytest.approx(128.4)

    def test_dv01_ladder_tool_synthetic(self, agent):
        data = json.loads(agent._get_dv01_ladder())
        assert "net_dv01" in data
        assert "dv01_by_tenor" in data

    def test_scenario_simulation_tool(self, agent):
        data = json.loads(agent._run_scenario_simulation(
            None, [-50, -25, 0, 25, 50]
        ))
        pnl = data["scenario_pnl"]
        assert "+25bp" in pnl
        # Net long → should lose on rate rises
        assert pnl["+25bp"] < 0
        assert pnl["-25bp"] > 0

    def test_vol_metrics_tool(self, agent):
        data = json.loads(agent._get_vol_metrics())
        assert "move_index" in data
        assert "vol_regime" in data

    def test_vol_metrics_fallback_unchanged_without_rate_history(self, agent):
        """No rate_history passed (the default) -> byte-identical to the
        original hardcoded stub, same as before this feature existed."""
        data = json.loads(agent._get_vol_metrics())
        assert data["move_index"] == 128.4
        assert data["vol_regime"] == "elevated"
        assert data["source"] == "synthetic"

    def test_vol_metrics_uses_real_data_when_rate_history_given(self):
        from data.ingestion.fred_ingestion import FREDIngestion

        fred = FREDIngestion(api_key="")
        sofr = fred.fetch("SOFR", start="2023-01-01")

        agent = RiskAgent(api_key="test-key", rate_history=sofr)
        data = json.loads(agent._get_vol_metrics())

        assert data["source"] == "realized"
        assert data["vol_regime"] in {"low", "normal", "elevated", "high"}
        # Real reading should not coincidentally equal the old hardcoded stub.
        assert data["move_index"] != 128.4

    def test_vol_metrics_falls_back_on_too_little_history(self):
        import pandas as pd
        short_series = pd.Series([4.3, 4.31, 4.29], index=pd.bdate_range("2025-01-01", periods=3))
        agent = RiskAgent(api_key="test-key", rate_history=short_series)
        data = json.loads(agent._get_vol_metrics())
        assert data["source"] == "synthetic"
        assert data["move_index"] == 128.4

    def test_risk_limit_check_within(self, agent):
        data = json.loads(agent._check_risk_limits(10_000, {}))
        assert data["within_limits"] is True
        assert data["flags"] == []

    def test_risk_limit_check_breach(self, agent):
        data = json.loads(agent._check_risk_limits(60_000, {}))
        assert data["within_limits"] is False
        assert len(data["flags"]) > 0


# ── StrategyAgent tests ──────────────────────────────────────────

class TestStrategyAgent:

    @pytest.fixture
    def agent(self):
        a = StrategyAgent(api_key="test-key")
        a.client = make_mock_client(MOCK_STRATEGY_JSON)
        return a

    def test_name(self, agent):
        assert agent.name == "strategy"

    def test_run_writes_strategy_output(self, agent):
        state = make_state()
        state["macro_context"] = MacroContext(
            rate_outlook=RateOutlook.BULLISH,
            cuts_expected_2025=2.0,
            key_themes=["disinflation", "two cuts"],
        )
        state["curve_analysis"] = CurveAnalysisOutput(
            curve_regime="flat", key_spreads={"2s5s": -24},
            zscores={"2s5s": -2.1}, signals=[], forward_rates={},
            raw_analysis="",
        )
        state["risk_report"] = RiskReport(
            net_dv01=4270, dv01_by_tenor={}, vol_regime="elevated",
            move_index=128.4, scenario_pnl={}, risk_flags=[],
            position_sizing={}, raw_analysis="",
        )
        result = agent.run(state)
        so = result["strategy_output"]
        assert isinstance(so, StrategyOutput)
        assert len(so.strategies) == 2
        assert so.top_strategy is not None
        assert so.action_required is True

    def test_strategies_sorted_by_confidence(self, agent):
        state = make_state()
        result = agent.run(state)
        strategies = result["strategy_output"].strategies
        confidences = [s.confidence for s in strategies]
        assert confidences == sorted(confidences, reverse=True)

    def test_build_context_with_all_agents(self, agent):
        state = make_state()
        state["macro_context"] = MacroContext(
            rate_outlook=RateOutlook.BULLISH,
            key_themes=["two cuts"],
        )
        state["curve_analysis"] = CurveAnalysisOutput(
            curve_regime="inverted", key_spreads={}, zscores={},
            signals=[], forward_rates={}, raw_analysis="test",
        )
        state["risk_report"] = RiskReport(
            net_dv01=1000, dv01_by_tenor={}, vol_regime="normal",
            move_index=95, scenario_pnl={}, risk_flags=[],
            position_sizing={}, raw_analysis="",
        )
        ctx = agent._build_context(state)
        assert "MACRO CONTEXT" in ctx
        assert "CURVE ANALYSIS" in ctx
        assert "RISK REPORT" in ctx

    def test_build_context_handles_missing_agents(self, agent):
        state = make_state()  # all None
        ctx = agent._build_context(state)
        assert "No upstream context" in ctx


# ── Orchestrator tests ───────────────────────────────────────────

class TestSOFROrchestrator:

    @pytest.fixture
    def orchestrator(self):
        orch = SOFROrchestrator(api_key="test-key")
        # Patch all four agents with mocked clients
        orch.macro_agent.client  = make_mock_client(MOCK_MACRO_JSON)
        orch.market_agent.client = make_mock_client(MOCK_MARKET_JSON)
        orch.risk_agent.client   = make_mock_client(MOCK_RISK_JSON)
        orch.strategy_agent.client = make_mock_client(MOCK_STRATEGY_JSON)
        return orch

    def test_run_returns_platform_state(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        assert isinstance(result, PlatformState)

    def test_run_populates_all_outputs(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        assert result["macro_context"] is not None
        assert result["curve_analysis"] is not None
        assert result["risk_report"] is not None
        assert result["strategy_output"] is not None

    def test_all_agents_reach_done(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        statuses = result["agent_statuses"]
        for agent_name, status in statuses.items():
            assert status == AgentStatus.DONE, f"{agent_name} not DONE: {status}"

    def test_no_errors_in_happy_path(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        assert result["errors"] == []

    def test_run_single_agent(self, orchestrator):
        result = orchestrator.run_single_agent("macro")
        assert result["macro_context"] is not None
        assert result["curve_analysis"] is None  # not run

    def test_run_single_agent_invalid(self, orchestrator):
        with pytest.raises(ValueError, match="Unknown agent"):
            orchestrator.run_single_agent("nonexistent")

    def test_messages_logged_by_all_agents(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        messages = result["messages"]
        agent_names = {m.split("]")[0].strip("[") for m in messages if "]" in m}
        assert "macro"    in agent_names
        assert "market"   in agent_names
        assert "risk"     in agent_names
        assert "strategy" in agent_names