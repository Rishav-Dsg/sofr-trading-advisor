"""
End-to-end integration test — Phase 1 + 2 + 3 wired together.

Runs the full pipeline with mocked Claude API calls so no API key
is needed. Verifies that data flows correctly from:
    FRED ingestion → curve builder → RAG store → agents → strategies

    pytest tests/test_integration.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Shared fixtures ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_fred_df():
    """Realistic synthetic FRED DataFrame covering 2 years."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-01", "2025-01-15")
    n = len(dates)
    noise = lambda std: np.cumsum(np.random.normal(0, std, n))

    df = pd.DataFrame({
        "sofr":          np.clip(5.3 + noise(0.02), 1.0, 8.0),
        "sofr_30d_avg":  np.clip(5.28 + noise(0.015), 1.0, 8.0),
        "sofr_90d_avg":  np.clip(5.27 + noise(0.012), 1.0, 8.0),
        "sofr_180d_avg": np.clip(5.25 + noise(0.01), 1.0, 8.0),
        "t_3m":          np.clip(5.32 + noise(0.025), 1.0, 8.0),
        "t_1y":          np.clip(5.0  + noise(0.03),  1.0, 8.0),
        "t_2y":          np.clip(4.72 + noise(0.025), 1.0, 8.0),
        "t_5y":          np.clip(4.48 + noise(0.02),  1.0, 8.0),
        "t_10y":         np.clip(4.28 + noise(0.015), 1.0, 8.0),
    }, index=dates)
    df.index.name = "date"
    return df


@pytest.fixture(scope="module")
def curve(synthetic_fred_df):
    from data.curve import SOFRCurveBuilder
    return SOFRCurveBuilder().build(synthetic_fred_df)


@pytest.fixture(scope="module")
def analytics():
    from data.curve import CurveAnalytics
    return CurveAnalytics()


@pytest.fixture(scope="module")
def spread_history(synthetic_fred_df, analytics):
    from data.curve import SOFRCurveBuilder, CurveAnalytics
    builder = SOFRCurveBuilder()
    history = builder.build_history(synthetic_fred_df, freq="W")
    return analytics.historical_spreads(history)


@pytest.fixture(scope="module")
def vector_store():
    """Populated in-memory vector store using synthetic Fed docs."""
    from rag.scrapers import FOMCMinutesScraper, FedSpeechScraper
    from rag.chunker import DocumentChunker
    from rag.vector_store import VectorStore

    store   = VectorStore()
    minutes  = FOMCMinutesScraper().fetch(max_docs=4)
    speeches = FedSpeechScraper().fetch(max_docs=4)
    chunks   = DocumentChunker().chunk_documents(minutes + speeches)
    store.ingest_chunks(chunks)
    return store


def mock_claude(response_json: str):
    """Build a minimal mock Anthropic client."""
    client = MagicMock()
    resp   = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content     = [MagicMock(type="text", text=response_json)]
    client.messages.create.return_value = resp
    return client


# ── Phase 1 integration ───────────────────────────────────────────

class TestPhase1Integration:
    """FRED ingestion → curve builder → analytics pipeline."""

    def test_curve_built_from_fred_df(self, curve):
        assert len(curve.tenors) > 0
        assert 0.01 < curve.rate_at(2.0) < 0.10

    def test_spread_history_has_all_labels(self, spread_history):
        expected = {"3m2y", "2s5s", "2s10s"}
        assert expected.issubset(set(spread_history.columns))

    def test_spread_zscores_computed(self, spread_history, analytics):
        zscores = analytics.spread_zscores(spread_history, window=20)
        assert not zscores.empty
        assert zscores.shape == spread_history.shape

    def test_scenario_pnl_direction(self, curve, analytics):
        positions = {"long_2y": (2.0, 10_000_000)}
        pnl = analytics.scenario_pnl(curve, positions)
        assert pnl.loc["−50bp", "TOTAL"] > 0
        assert pnl.loc["+50bp", "TOTAL"] < 0

    def test_dv01_ladder_net(self, curve, analytics):
        positions = {
            "long_1y":  (1.0,  5_000_000),
            "short_5y": (5.0, -3_000_000),
        }
        df = analytics.dv01_ladder(curve, positions)
        net = df.loc["NET", "dv01_usd"]
        manual = curve.dv01(1.0, 5_000_000) + curve.dv01(5.0, -3_000_000)
        assert abs(net - manual) < 1.0


# ── Phase 2 integration ───────────────────────────────────────────

class TestPhase2Integration:
    """Scraper → chunker → vector store → retrieval."""

    def test_store_has_documents(self, vector_store):
        stats = vector_store.stats()
        assert stats["total"] > 0

    def test_fomc_query_returns_results(self, vector_store):
        results = vector_store.query("rate cuts 2025 FOMC", n_results=3)
        assert len(results) > 0
        assert all(r.score >= 0 for r in results)

    def test_sofr_query_returns_sofr_content(self, vector_store):
        results = vector_store.query("SOFR futures term rate", n_results=3)
        combined = " ".join(r.text for r in results).lower()
        assert any(kw in combined for kw in ["sofr", "rate", "federal", "monetary"])

    def test_date_filter_works(self, vector_store):
        # All synthetic docs are from 2024-2025; filter to after 2024-06-01
        results = vector_store.query(
            "monetary policy",
            n_results=5,
            date_from="2024-06-01",
        )
        for r in results:
            if r.date:
                assert r.date >= "2024-06-01"

    def test_source_filter_minutes_only(self, vector_store):
        results = vector_store.query(
            "rate path",
            n_results=5,
            where={"source": "fomc_minutes"},
        )
        for r in results:
            assert r.source == "fomc_minutes"

    def test_chunker_overlap(self):
        from rag.models import FedDocument
        from rag.chunker import DocumentChunker

        # Use distinct words so adjacent chunks aren't accidentally identical
        doc = FedDocument(
            source="fomc_minutes", date="2025-01-01",
            title="Test", text=" ".join(f"word{i}" for i in range(500)),
        )
        # Small chunk size so 500 words produce multiple chunks
        chunks = DocumentChunker(chunk_size=50, overlap=10).chunk_documents([doc])
        assert len(chunks) > 1
        # Verify overlap: last words of chunk N appear in chunk N+1
        w0 = chunks[0].text.split()
        w1 = chunks[1].text.split()
        overlap_words = set(w0[-10:]) & set(w1[:10])
        assert len(overlap_words) > 0


# ── Phase 3 integration ───────────────────────────────────────────

class TestPhase3Integration:
    """Full 4-agent pipeline wired to Phase 1 + 2 data."""

    MOCK_MACRO = json.dumps({
        "rate_outlook": "bullish", "cuts_expected_2025": 2.0,
        "next_move_probability": {"cut": 0.65, "hold": 0.33, "hike": 0.02},
        "key_themes": ["Labor market cooling", "PCE on target", "Two cuts in 2025"],
        "relevant_quotes": ["Waller: two cuts remain base case"],
        "source_docs": ["FOMC Minutes Jan 2025"],
        "confidence": 0.72,
        "raw_analysis": "Fed communications point to clear easing bias.",
    })

    MOCK_MARKET = json.dumps({
        "curve_regime": "flat/slightly inverted",
        "key_spreads": {"3m2y": -59.0, "2s5s": -24.0},
        "zscores": {"3m2y": -2.14, "2s5s": -0.73},
        "signals": [{
            "name": "3m2y Reversal", "spread_label": "3m2y",
            "current_bps": -59.0, "zscore": -2.14,
            "direction": "long", "rationale": "Extreme inversion.", "confidence": 0.76,
        }],
        "forward_rates": {"1y_start 1y_fwd": 4.65},
        "raw_analysis": "Flat/inverted curve with extreme short-end.",
    })

    MOCK_RISK = json.dumps({
        "net_dv01": 4270.0,
        "dv01_by_tenor": {"SR3H5": 820.0, "SR3H6": -605.0},
        "vol_regime": "elevated", "move_index": 128.4,
        "scenario_pnl": {"-50bp": 213500, "Base": 0, "+50bp": -213500},
        "risk_flags": [], "position_sizing": {"bull_flattener": 8_000_000},
        "raw_analysis": "Net long DV01, elevated vol.",
    })

    MOCK_STRATEGY = json.dumps({
        "strategies": [{
            "name": "Bull Flattener H5-Z5",
            "description": "Long SR3H5, short SR3Z5",
            "direction": "long",
            "instruments": ["SR3H5", "SR3Z5"],
            "entry_rationale": "3m2y at 2.1σ extreme.",
            "risk_rationale": "Elevated MOVE warrants half-size.",
            "dv01_target": 2500.0, "confidence": 0.76,
            "macro_aligned": True, "time_horizon": "3m",
        }],
        "market_summary": "Flat/inverted curve, two cuts priced.",
        "action_required": True,
        "top_strategy_index": 0,
    })

    @pytest.fixture
    def orchestrator(self, curve, analytics, spread_history, vector_store):
        from agents.orchestrator import SOFROrchestrator
        orch = SOFROrchestrator(
            api_key="test-key",
            vector_store=vector_store,
            curve=curve,
            curve_analytics=analytics,
            spread_history=spread_history,
            sofr_rate=5.307,
        )
        orch.macro_agent.client    = mock_claude(self.MOCK_MACRO)
        orch.market_agent.client   = mock_claude(self.MOCK_MARKET)
        orch.risk_agent.client     = mock_claude(self.MOCK_RISK)
        orch.strategy_agent.client = mock_claude(self.MOCK_STRATEGY)
        return orch

    def test_full_pipeline_runs(self, orchestrator):
        result = orchestrator.run(query="auto", run_date="2025-01-15")
        assert result is not None

    def test_all_outputs_populated(self, orchestrator):
        result = orchestrator.run()
        assert result["macro_context"]   is not None
        assert result["curve_analysis"]  is not None
        assert result["risk_report"]     is not None
        assert result["strategy_output"] is not None

    def test_macro_uses_vector_store(self, orchestrator):
        """MacroAgent should query the real vector store when available."""
        results = orchestrator.macro_agent.vector_store.query(
            "rate cuts FOMC 2025", n_results=3
        )
        assert len(results) > 0, "Vector store should have relevant docs"

    def test_market_uses_live_curve(self, orchestrator):
        """MarketStructureAgent should return live curve data."""
        data = json.loads(orchestrator.market_agent._get_curve_data())
        assert "rates_pct" in data
        # Should not be using synthetic fallback since curve is provided
        assert data.get("source") != "synthetic"

    def test_risk_dv01_uses_live_curve(self, orchestrator):
        """RiskAgent DV01 should be computed from the real curve."""
        data = json.loads(orchestrator.risk_agent._get_dv01_ladder())
        assert "net_dv01" in data
        assert data.get("source") != "synthetic"

    def test_strategies_are_ranked(self, orchestrator):
        result = orchestrator.run()
        strategies = result["strategy_output"].strategies
        confidences = [s.confidence for s in strategies]
        assert confidences == sorted(confidences, reverse=True)

    def test_macro_rate_outlook_is_bullish(self, orchestrator):
        result = orchestrator.run()
        from agents.state import RateOutlook
        assert result["macro_context"].rate_outlook == RateOutlook.BULLISH

    def test_risk_vol_regime(self, orchestrator):
        result = orchestrator.run()
        assert result["risk_report"].vol_regime == "elevated"

    def test_no_errors(self, orchestrator):
        result = orchestrator.run()
        assert result["errors"] == []

    def test_agent_messages_present(self, orchestrator):
        result = orchestrator.run()
        msgs = result["messages"]
        assert len(msgs) >= 4  # at least one per agent

    def test_curve_shock_propagates_to_pnl(self, curve, analytics):
        """Verify that a shocked curve has different DV01s than the base curve."""
        positions = {"long_2y": (2.0, 10_000_000)}

        base_dv01    = curve.dv01(2.0, 10_000_000)
        shocked      = curve.apply_shock(50, kind="parallel")
        shocked_dv01 = shocked.dv01(2.0, 10_000_000)

        # After a parallel +50bp shock, rates are higher → discount factors smaller
        # → DV01 (notional × tenor × DF × 0.0001) should decrease
        assert shocked_dv01 < base_dv01

        # Base P&L is 0 in both cases
        base_pnl    = analytics.scenario_pnl(curve, positions)
        shocked_pnl = analytics.scenario_pnl(shocked, positions)
        assert abs(base_pnl.loc["Base", "TOTAL"]) < 1.0
        assert abs(shocked_pnl.loc["Base", "TOTAL"]) < 1.0


# ── API serialisation integration ────────────────────────────────

class TestAPISerialisation:
    """Verify the FastAPI serialiser handles all state shapes cleanly."""

    def test_empty_state_serialises(self):
        from api.main import _serialize_state
        from agents.state import PlatformState
        state = PlatformState.initial("2025-01-15")
        out = _serialize_state(state)
        assert out["run_date"] == "2025-01-15"
        # macro_context should either be absent from output or explicitly None
        mc = out.get("macro_context")
        assert mc is None

    def test_full_state_serialises(self):
        from api.main import _serialize_state
        from agents.state import (
            PlatformState, MacroContext, RateOutlook,
            CurveAnalysisOutput, RiskReport, StrategyOutput,
            TradingStrategy, StrategyDirection,
        )

        state = PlatformState.initial("2025-01-15")
        state["macro_context"] = MacroContext(
            rate_outlook=RateOutlook.BULLISH,
            cuts_expected_2025=2.0,
            next_move_probability={"cut": 0.6, "hold": 0.4},
            key_themes=["theme1", "theme2"],
            relevant_quotes=["quote"],
            source_docs=["doc"],
            confidence=0.72,
            raw_analysis="analysis text",
        )
        state["curve_analysis"] = CurveAnalysisOutput(
            curve_regime="flat", key_spreads={"2s5s": -24},
            zscores={"2s5s": -2.1}, signals=[], forward_rates={},
            raw_analysis="curve analysis",
        )
        state["risk_report"] = RiskReport(
            net_dv01=4270, dv01_by_tenor={"SR3H5": 820},
            vol_regime="elevated", move_index=128.4,
            scenario_pnl={"+25bp": -106750}, risk_flags=[],
            position_sizing={}, raw_analysis="risk analysis",
        )
        state["strategy_output"] = StrategyOutput(
            strategies=[TradingStrategy(
                "Bull Flattener", "desc", StrategyDirection.LONG,
                ["SR3H5", "SR3Z5"], "rationale", "risk", 2500, 0.76, True, "3m",
            )],
            top_strategy=None,
            market_summary="summary",
            action_required=True,
            generated_at="2025-01-15T10:00:00",
        )

        out = _serialize_state(state)

        # All sections present and JSON-serialisable
        import json
        serialised = json.dumps(out)  # should not raise
        assert '"rate_outlook": "bullish"' in serialised
        assert '"curve_regime": "flat"'   in serialised
        assert '"vol_regime": "elevated"' in serialised
        assert '"Bull Flattener"'         in serialised